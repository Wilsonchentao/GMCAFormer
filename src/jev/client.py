"""Jev 决策层客户端。

Jev 的设计范式是"判别式决策"而非"生成式续写"：给定问题与闭合候选集，一次性返回
    Choice(选一个) / Noul(判是否) / Score(评等级)  + 置信度
输出只有标签与数值，不产出自然语言推理。

本模块提供该范式的工程实现：
  * 三种决策接口：choice / noul / score
  * 严格输出格式约束 + 多级解析器（正则 -> 位置启发式 -> 弃权）
  * 逐次调用的延迟/耗时/失败审计日志
  * 本地缓存（内容寻址），避免重复付费
  * 并发调用（ThreadPool），供大批量离线标注

注意：本实现面向"接口语义 + 输出鲁棒性 + 置信度校准"，不假定后端一定是纯判别式
决策模型；后端若带思维链，解析器会剥离并记录 raw 响应，格式错误率作为可报告指标。
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Iterable, Sequence

__all__ = [
    "JevConfig",
    "Decision",
    "JevClient",
    "JevError",
]


class JevError(RuntimeError):
    """决策层调用失败（网络、鉴权、不可解析）。"""


# --------------------------------------------------------------------------- #
# 配置
# --------------------------------------------------------------------------- #
@dataclass
class JevConfig:
    """决策层与评审模型的连接配置。

    凭据优先取环境变量，其次读取 CodeBuddy 的自定义模型清单
    (~/.codebuddy/models.json)，以便与用户在 IDE 中配置的模型保持一致。
    """

    base_url: str = "https://api.icompify.com/v1"
    api_key: str = ""

    # 决策接口的模型分工
    choice_model: str = "jev-intern"
    noul_model: str = "jev-clef"
    score_model: str = "jev-intern"

    # 论文评审用模型
    review_models: tuple[str, ...] = ("deepseek-v4.1-flash", "glm-5.3", "kimi-k2.6")

    timeout: float = 180.0
    max_retries: int = 4
    max_tokens: int = 4000
    temperature: float = 0.0
    cache_dir: Path | None = None

    # 审计日志
    audit_path: Path | None = None

    @classmethod
    def from_env(cls, **overrides: Any) -> "JevConfig":
        base_url = os.environ.get("JEV_BASE_URL", "")
        api_key = os.environ.get("JEV_API_KEY", "")
        models_file = Path.home() / ".codebuddy" / "models.json"

        if (not base_url or not api_key) and models_file.exists():
            try:
                raw = json.loads(models_file.read_text())
                first = raw["models"][0]
                base_url = base_url or first.get("url", "")
                api_key = api_key or first.get("apiKey", "")
            except Exception:  # pragma: no cover - 配置损坏时退化为纯环境变量
                pass

        cfg = cls(base_url=base_url.rstrip("/"), api_key=api_key)
        for k, v in overrides.items():
            setattr(cfg, k, v)
        if cfg.cache_dir:
            cfg.cache_dir = Path(cfg.cache_dir)
            cfg.cache_dir.mkdir(parents=True, exist_ok=True)
        if cfg.audit_path:
            cfg.audit_path = Path(cfg.audit_path)
            cfg.audit_path.parent.mkdir(parents=True, exist_ok=True)
        return cfg

    @property
    def enabled(self) -> bool:
        return bool(self.base_url and self.api_key)


# --------------------------------------------------------------------------- #
# 决策结果
# --------------------------------------------------------------------------- #
@dataclass
class Decision:
    """一次决策的完整记录。

    label      闭合候选集中的标签；无法解析时为 None
    confidence 模型自报置信度 [0,1]；缺失时为 None
    score      对应标签的原始分数（若模型给出概率分布则取该标签概率）
    raw        原始响应文本（用于错误分析与审计）
    latency    端到端耗时（秒）
    parsed     是否成功解析为合法标签
    abstained  是否因不可解析而弃权
    cached     是否命中本地缓存
    error      错误信息（若有）
    meta       附加元数据（接口类型、选项集等）
    """

    label: str | None
    confidence: float | None
    score: float | None
    raw: str
    latency: float = 0.0
    parsed: bool = False
    abstained: bool = False
    cached: bool = False
    error: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# --------------------------------------------------------------------------- #
# 输出解析
# --------------------------------------------------------------------------- #
_THINK_PATTERNS = [
    re.compile(r"Thinking Process\s*:", re.I),
    re.compile(r"<think>", re.I),
]
_TAG_RE = re.compile(r"<[^>]{1,24}>")
_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")


def _strip_reasoning(text: str) -> str:
    """剥离思维链包装，保留最终作答段。"""
    for pat in _THINK_PATTERNS:
        if pat.search(text):
            idx = pat.search(text).start()
            tail = text[idx:]
            # 思维链之后常见的收尾标记
            for closer in ("</think>", "</think>", "\n\n**", "\nAnswer", "\nANSWER"):
                if closer in tail:
                    tail = tail[tail.find(closer) + len(closer):]
                    break
            else:
                tail = tail.rsplit("\n\n", 1)[-1]
            text = tail
    text = _TAG_RE.sub(" ", text)
    return text.strip()


def _extract_confidence(text: str) -> float | None:
    """抽取置信度：优先 CONF/CONFIDENTENCE 字段，其次 0-1 小数，最后百分数。"""
    m = re.search(r"(?:conf(?:idence)?|置信度)\s*[:=＝]?\s*([01](?:\.\d+)?|\.\d+)", text, re.I)
    if m:
        try:
            v = float(m.group(1))
            if 0.0 <= v <= 1.0:
                return v
        except ValueError:
            pass
    m = re.search(r"([01](?:\.\d+)?|\.\d+)\s*%", text)
    if m:
        try:
            return float(m.group(1)) / 100.0
        except ValueError:
            pass
    return None


#: 显式标签字段（允许全角冒号、竖线）
_LABEL_FIELD_RE = re.compile(
    r"(?:label|answer|choice|结论|答案|选择|标签)\s*[:=＝]\s*[\"“']?([^|\n\"”']{1,60})",
    re.I,
)


def _extract_label(text: str, options: Sequence[str]) -> str | None:
    """在自由文本中定位属于候选集的标签。

    策略（按可靠性排序）：
      1. 显式 LABEL= / 答案: 字段 —— 取全文最后一次出现，避免被思维链中的举例干扰
      2. 最后一次出现的候选标签
      3. 序号引用（选项 3 -> 第三个标签）
    """
    norm = {o.lower(): o for o in options}
    # 1) 显式字段（全文扫描，取最后一个）
    for cand in reversed(_LABEL_FIELD_RE.findall(text)):
        cand = cand.strip().strip("\"'“”` ")
        if cand.lower() in norm:
            return norm[cand.lower()]
        # 字段里可能带修饰，如 "impact (击球)"，取首个匹配到的候选
        for o in options:
            if o.lower() in cand.lower():
                return o
    # 2) 候选标签出现（取最后一次，避免命中选项清单本身）
    hits = []
    for o in options:
        for mm in re.finditer(re.escape(o), text, re.I):
            hits.append((mm.start(), o))
    if hits:
        hits.sort()
        return norm[hits[-1][1].lower()]
    # 3) 序号
    m = re.search(r"(?:option|选项)\s*#?\s*(\d+)", text, re.I)
    if m:
        idx = int(m.group(1)) - 1
        if 0 <= idx < len(options):
            return options[idx]
    return None


# --------------------------------------------------------------------------- #
# 客户端
# --------------------------------------------------------------------------- #
class JevClient:
    """Jev 风格决策层客户端。"""

    def __init__(self, config: JevConfig | None = None):
        self.cfg = config or JevConfig.from_env()
        if not self.cfg.enabled:
            raise JevError(
                "未找到 API 凭据：请设置 JEV_BASE_URL / JEV_API_KEY，"
                "或确认 ~/.codebuddy/models.json 存在。"
            )
        self._lock = threading.Lock()
        self._audit_fh = None
        if self.cfg.audit_path:
            self._audit_fh = self.cfg.audit_path.open("a", encoding="utf-8")

    # -- 底层 HTTP ---------------------------------------------------------- #
    def _post(self, model: str, messages: list[dict[str, str]], **kw: Any) -> tuple[str, float]:
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": kw.get("max_tokens", self.cfg.max_tokens),
            "temperature": kw.get("temperature", self.cfg.temperature),
        }
        if kw.get("response_format"):
            payload["response_format"] = kw["response_format"]
        body = json.dumps(payload).encode()
        last_err: Exception | None = None
        for attempt in range(self.cfg.max_retries):
            t0 = time.time()
            try:
                req = urllib.request.Request(
                    f"{self.cfg.base_url}/chat/completions",
                    data=body,
                    headers={
                        "Content-Type": "application/json",
                        "Authorization": f"Bearer {self.cfg.api_key}",
                    },
                )
                with urllib.request.urlopen(req, timeout=self.cfg.timeout) as resp:
                    data = json.loads(resp.read())
                msg = data["choices"][0]["message"]
                # 不同后端把思维链放在 reasoning / reasoning_content / content
                content = msg.get("content")
                if not content:
                    content = msg.get("reasoning_content") or msg.get("reasoning") or ""
                return content, time.time() - t0
            except urllib.error.HTTPError as e:  # 鉴权/配额错误不重试
                detail = e.read()[:200].decode("utf-8", "ignore")
                if e.code in (401, 403, 404):
                    raise JevError(f"HTTP {e.code}: {detail}") from e
                last_err = e
            except Exception as e:  # 网络抖动、超时 -> 退避重试
                last_err = e
            time.sleep(min(2 ** attempt, 8))
        raise JevError(f"调用失败: {last_err}")

    # -- 缓存与审计 --------------------------------------------------------- #
    def _cache_key(self, model: str, messages: list[dict[str, str]], extra: str) -> str:
        blob = json.dumps([model, messages, extra], sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(blob.encode()).hexdigest()

    def _cache_get(self, key: str) -> dict | None:
        if not self.cfg.cache_dir:
            return None
        p = self.cfg.cache_dir / f"{key}.json"
        if p.exists():
            try:
                return json.loads(p.read_text())
            except Exception:
                return None
        return None

    def _cache_put(self, key: str, value: dict) -> None:
        if not self.cfg.cache_dir:
            return
        p = self.cfg.cache_dir / f"{key}.json"
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(value, ensure_ascii=False))
        tmp.replace(p)

    def _audit(self, record: dict) -> None:
        if not self._audit_fh:
            return
        with self._lock:
            self._audit_fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            self._audit_fh.flush()

    # -- 公共决策接口 ------------------------------------------------------- #
    def _decide(
        self,
        interface: str,
        model: str,
        question: str,
        context: str,
        options: Sequence[str],
        system: str | None = None,
        option_defs: dict[str, str] | None = None,
        **kw: Any,
    ) -> Decision:
        key = self._cache_key(model, [{"q": question, "c": context, "d": option_defs,
                                       "sys": system or _default_system(interface, options)}],
                              interface + "|" + "|".join(options))
        cached = self._cache_get(key)
        if cached is not None:
            d = Decision(**cached)
            d.cached = True
            return d

        opt_block = "\n".join(
            f"- {o}" + (f"  [{option_defs[o]}]" if option_defs and o in option_defs else "")
            for o in options
        )
        messages = [
            {"role": "system", "content": system or _default_system(interface, options)},
            {"role": "user", "content": f"{context}\n\nQUESTION: {question}\n\nOPTIONS:\n{opt_block}"
                                        "\n\nANSWER (single line):"},
        ]
        try:
            raw, latency = self._post(model, messages, **kw)
        except JevError as e:
            d = Decision(None, None, None, "", latency=0.0, parsed=False, abstained=True,
                         error=str(e), meta={"interface": interface, "model": model})
            self._audit(d.to_dict())
            return d

        text = _strip_reasoning(raw)
        label = _extract_label(text, options)
        conf = _extract_confidence(text)
        # 从标签同段的概率里取 score
        score = None
        m = re.search(rf"{re.escape(label)}[^0-9]{{0,12}}([01](?:\.\d+)?|\.\d+)", text, re.I) if label else None
        if m:
            try:
                score = float(m.group(1))
            except ValueError:
                score = None

        d = Decision(
            label=label,
            confidence=conf,
            score=score,
            raw=raw,
            latency=latency,
            parsed=label is not None,
            abstained=label is None,
            meta={"interface": interface, "model": model, "n_options": len(options)},
        )
        self._cache_put(key, d.to_dict())
        self._audit(d.to_dict())
        return d

    def choice(self, question: str, context: str, options: Sequence[str],
               option_defs: dict[str, str] | None = None, **kw: Any) -> Decision:
        """Choice：从闭合候选集中选一个。

        option_defs 给出各候选的边界说明（管什么、不管什么）。这是 Jev 范式的关键：
        候选集与边界说明是"知识"的载体，改写它们即可改变决策行为，无需重新标注或重训。
        """
        return self._decide("choice", self.cfg.choice_model, question, context, options,
                            option_defs=option_defs, **kw)

    def noul(self, question: str, context: str, option_defs: dict[str, str] | None = None,
             **kw: Any) -> Decision:
        """Noul：是/否二元判断。"""
        return self._decide("noul", self.cfg.noul_model, question, context, ["YES", "NO"],
                            option_defs=option_defs, **kw)

    def score(self, question: str, context: str, levels: Sequence[str],
              option_defs: dict[str, str] | None = None, **kw: Any) -> Decision:
        """Score：分级评分（等级集合即闭合候选集）。"""
        return self._decide("score", self.cfg.score_model, question, context, levels,
                            option_defs=option_defs, **kw)

    # -- 批量 --------------------------------------------------------------- #
    def batch(
        self,
        fn,
        items: Iterable[Any],
        workers: int = 8,
        desc: str = "decision",
    ) -> list[Any]:
        """并发执行决策任务。fn 为单参数可调用对象。"""
        items = list(items)
        out: list[Any] = [None] * len(items)
        done = 0
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(fn, it): i for i, it in enumerate(items)}
            for fut in futs:
                pass
            for fut, i in futs.items():
                out[i] = fut.result()
                done += 1
                if done % max(1, len(items) // 10) == 0 or done == len(items):
                    el = time.time() - t0
                    print(f"  [{desc}] {done}/{len(items)}  {el:.1f}s", flush=True)
        return out

    # -- 评审（论文三模型打分） --------------------------------------------- #
    def review(self, model: str, system: str, user: str, **kw: Any) -> tuple[str, float]:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        return self._post(model, messages, **kw)

    def close(self) -> None:
        if self._audit_fh:
            self._audit_fh.close()
            self._audit_fh = None


_FEWSHOT = """EXAMPLES
Q: Which motion phase contains the frame of maximum wrist speed?
OPTIONS: ready | impact | recovery
CONTEXT: wrist speed 0.2 m/s until frame 62, 9.2 m/s at frame 87, 1.1 m/s by frame 110.
A: LABEL=impact | SCORE=0.97 | CONF=0.94

Q: Does the measurement exceed the 15 degree knee-valgus threshold?
OPTIONS: YES | NO
CONTEXT: measured knee valgus 22.3 deg; threshold 15 deg.
A: LABEL=YES | SCORE=0.99 | CONF=0.96

Q: Grade the landing severity on the 0-3 LESS scale.
OPTIONS: 0: no errors | 1: low | 2: moderate | 3: high
CONTEXT: nine observable LESS items scored as errors.
A: LABEL=3: high | SCORE=0.92 | CONF=0.90
"""


def _default_system(interface: str, options: Sequence[str]) -> str:
    """构造抑制思维链、强化闭合输出的系统提示。

    采用"few-shot 锚定"策略：给出一个与任务同构的示例锚定输出格式，
    这是提升判别式决策接口合规率最有效的手段（见 scripts/probe_jev.py 的
    格式消融：bare-options vs few-shot-anchored）。
    """
    opt_str = " | ".join(options)
    head = (
        "You are a decision model. You do not write prose; you return one label from a "
        "closed option set together with a confidence value.\n"
        "Reply with EXACTLY one line and nothing else:\n"
        "LABEL=<one allowed label> | SCORE=<0-1 float> | CONF=<0-1 float>\n"
        "Never output a label outside the allowed set. Never explain. Never reason aloud.\n\n"
    )
    if interface == "noul":
        head += "Allowed labels: YES | NO\n\n"
    elif interface == "score":
        head += f"Allowed labels: {opt_str}\n\n"
    else:
        head += f"Allowed labels: {opt_str}\n\n"
    return head + _FEWSHOT
