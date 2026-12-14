"""筛查决策层：指标抽取、不确定性估计、参考规则与三类决策策略。

本模块实现 B 篇效度链路的**最后一段**：由派生运动学指标得到筛查分层。

指标层（从 3D 姿态 -> 可解释指标）
    触地窗口（初始触地帧 ± w）：
        knee_valgus_contact   膝外翻绝对值最大值（额状面）
        knee_flexion_contact  膝屈曲最小值（矢状面）
        trunk_flexion_contact 躯干前倾
        shank_tilt_contact    小腿相对重力倾角
    冲击窗口（最大腕速帧 ± w）：
        shoulder_abduction_impact / elbow_flexion_impact
    全局：knee_flexion_max / trunk_flexion_max / wrist_speed_max

质量层（**无需参考真值即可计算**，是弃权闸门的输入）
    骨长自洽性 bone_cv：同一帧内各骨段长度的相对标准差。几何抖动或检测噪声会使其升高。
    由论文第 6 节的效度上限公式 Δθ ≈ √2·e/L 反推角度不确定度：
        e_L = bone_cv × 平均骨长
        Δθ(L1,L2) = √2 · e_L · sqrt(1/L1² + 1/L2²)   （弧度 -> 度）

决策策略（同一组指标上比较）
    cascade      文献阈值的阈值级联（LESS 风格）
    jev          Jev 闭合选项决策层（choice + noul + score 三接口）
    logistic     以同一组指标为输入、经 Platt 校准的逻辑回归（对照）
    oracle       同一规则作用于**无误差参考**指标 -> 端到端误差的上界

参考分层（reference stratum）
    以**留一被试**的队列中位数与 MAD 构造"群体常模"，按稳健 z 分数分层：
    |z| > 2 -> elevated；|z| > 1 -> borderline；否则 low。
    该分层是**技术动作偏离分层**，不是临床诊断（数据不含临床标签）。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from src.clinical.biomechanics import event_frames, joint_angles

STRATA = ("low", "borderline", "elevated")
EVENT_KEYS = ("initial_contact", "max_knee_flexion", "impact")

#: 指标定义：键 -> (中文名, 单位, 是否越大越异常)
INDICATOR_SPEC = {
    "knee_valgus_contact": ("触地膝外翻", "deg", True),
    "knee_flexion_contact": ("触地膝屈曲", "deg", False),
    "trunk_flexion_contact": ("触地躯干前倾", "deg", True),
    "shank_tilt_contact": ("触地小腿倾角", "deg", True),
    "knee_flexion_max": ("最大膝屈曲", "deg", False),
    "trunk_flexion_max": ("最大躯干前倾", "deg", True),
    "shoulder_abduction_impact": ("冲击肩外展", "deg", True),
    "elbow_flexion_impact": ("冲击肘屈曲", "deg", True),
    "wrist_speed_max": ("最大腕速", "m/s", True),
}

#: 文献阈值的阈值级联（LESS 风格）
CASCADE_THRESHOLDS = {
    "knee_valgus_contact": 15.0,
    "knee_flexion_contact": 60.0,     # 触地时膝屈曲过浅
    "trunk_flexion_contact": 45.0,
    "shoulder_abduction_impact": 150.0,
}

Z_ELEVATED = 2.0
Z_BORDERLINE = 1.0

_BONES = [(1, 2), (2, 3), (4, 5), (5, 6), (11, 12), (12, 13), (14, 15), (15, 16),
          (11, 14), (1, 4)]
#: 说明：只包含**长度应当恒定的解剖骨**。骨-骨距离的"时间变异"才是几何自洽性的
#: 正确度量（同一根骨不应随时间伸缩）；跨肢体的对角线会随姿态变化，必须排除。


# --------------------------------------------------------------------------- #
# 几何质量
# --------------------------------------------------------------------------- #
def bone_self_consistency(poses: np.ndarray) -> dict:
    """骨长自洽性：每根解剖骨沿**时间**的长度变异系数，再取中位数。

    几何一致的骨架，其每根骨的长度在整段序列内近似恒定；检测噪声或三角化抖动
    会使某些骨"伸缩"，其变异系数随之升高。该量**无需参考真值**即可计算，
    因此可作为部署时的测量质量信号。

    注意：必须按"同骨沿时间"的变异来度量。若改为"不同骨之间的尺寸差异"，
    得到的数值只反映解剖尺寸的异质性（例如髋宽 226 mm 与股骨 410 mm 的差距），
    而与几何抖动无关（实测会把 CV 从 ~0.02 抬到 ~0.27）。
    """
    P = np.asarray(poses, dtype=np.float64)
    L = np.stack([np.linalg.norm(P[:, a] - P[:, b], axis=-1) for a, b in _BONES], -1)
    per_bone_cv = L.std(axis=0) / np.maximum(L.mean(axis=0), 1e-9)
    bone_len = np.median(L, axis=0)
    bone_cv = float(np.median(per_bone_cv))
    return {"bone_cv": bone_cv,
            "bone_cv_per_bone": per_bone_cv.tolist(),
            "bone_len_per_bone": bone_len.tolist(),
            "mean_bone_len": float(np.median(bone_len)),
            "e_L": bone_cv * float(np.median(bone_len))}


def angle_uncertainty_deg(e_L: float, L1: float, L2: float) -> float:
    """由骨长自洽性推出的角度不确定度（度）。"""
    if L1 <= 1e-6 or L2 <= 1e-6:
        return float("nan")
    rad = math.sqrt(2.0) * e_L * math.sqrt(1.0 / L1 ** 2 + 1.0 / L2 ** 2)
    return math.degrees(rad)


# --------------------------------------------------------------------------- #
# 指标抽取
# --------------------------------------------------------------------------- #
@dataclass
class Segment:
    """一个待评估的运动片段。"""
    subject: str
    activity: str
    setting: str
    source: str            # 'reference' | 'estimate'
    poses: np.ndarray      # (T,17,3) 协议关节
    up: np.ndarray
    fps: float
    events: dict = field(default_factory=dict)
    indicators: dict = field(default_factory=dict)
    uncertainties: dict = field(default_factory=dict)
    quality: dict = field(default_factory=dict)
    extra_quality: dict = field(default_factory=dict)

    @property
    def key(self) -> str:
        return f"{self.setting}/{self.subject}/{self.activity}"


def _window(center: int, n: int, w: int) -> slice:
    return slice(max(0, center - w), min(n, center + w + 1))


def extract_indicators(poses: np.ndarray, up: np.ndarray, fps: float,
                       window: int = 3) -> tuple[dict, dict]:
    """从姿态序列抽取筛查指标与几何质量。返回 (indicators, quality)。"""
    P = np.asarray(poses, dtype=np.float64)
    T = P.shape[0]
    ang = joint_angles(P, up=up)
    ev = event_frames(P, fps=fps, up=up)

    ic = int(ev["initial_contact"][0])
    imp = int(ev["impact"][0])
    mkw = int(ev["max_knee_flexion"][0])
    w_ic = _window(ic, T, window)
    w_im = _window(imp, T, window)

    valgus = np.maximum(ang["knee_valgus_L"], ang["knee_valgus_R"])
    flex = np.minimum(ang["knee_flexion_L"], ang["knee_flexion_R"])
    shank = 0.5 * (ang["shank_tilt_L"] + ang["shank_tilt_R"])
    abd = np.maximum(ang["shoulder_abduction_L"], ang["shoulder_abduction_R"])
    elb = np.minimum(ang["elbow_flexion_L"], ang["elbow_flexion_R"])

    wrist = P[:, [13, 16], :]
    wspeed = np.linalg.norm(np.diff(wrist, axis=0), axis=-1).mean(axis=1)
    if wspeed.size < 2:
        wspeed = np.zeros(1)

    ind = {
        "knee_valgus_contact": float(np.max(valgus[w_ic])),
        "knee_flexion_contact": float(np.min(flex[w_ic])),
        "trunk_flexion_contact": float(np.abs(ang["trunk_flexion"][ic])),
        "shank_tilt_contact": float(np.max(np.abs(shank[w_ic]))),
        "knee_flexion_max": float(np.max(flex)),
        "trunk_flexion_max": float(np.max(np.abs(ang["trunk_flexion"]))),
        "shoulder_abduction_impact": float(np.max(abd[w_im])),
        "elbow_flexion_impact": float(np.min(elb[w_im])),
        "wrist_speed_max": float(np.max(wspeed)),
    }
    quality = bone_self_consistency(P)
    quality.update({
        "event_initial_contact": ic,
        "event_impact": imp,
        "event_max_knee_flexion": mkw,
        "n_frames": T,
        "contact_interior": bool(5 <= ic <= T - 6),
        "impact_interior": bool(5 <= imp <= T - 6),
    })
    return ind, quality


def segment_uncertainties(indicators: dict, quality: dict) -> dict:
    """为每个指标给出不确定度（角度: 度；速度: m/s）。

    误差来源优先级：
      1. **回投影残差**（若可用）：像素残差 -> 深度不确定度 σ_Z = σ_px·Z/f，
         再经 Δθ ≈ √2·e/L 换算为角度不确定度。该信号**无需参考真值**即可获得，
         且与实际误差同源，因此是最可部署的估计。
      2. **骨长自洽性**（兜底）：e_L = bone_cv × 平均骨长。
    """
    m = quality["mean_bone_len"]
    seg, seg2, upper, fore = m * 0.9, m * 0.9, m * 0.5, m * 0.5

    e_L = quality.get("e_L", 0.0)
    sigma_px = quality.get("reproj_rms_px")
    depth = quality.get("mean_depth_m")
    focal = quality.get("mean_focal_px")
    if sigma_px is not None and depth and focal:
        e_L = float(sigma_px) * float(depth) / float(focal)

    out = {
        "knee_valgus_contact": angle_uncertainty_deg(e_L, seg, seg2),
        "knee_flexion_contact": angle_uncertainty_deg(e_L, seg, seg2),
        "trunk_flexion_contact": angle_uncertainty_deg(e_L, m, m),
        "shank_tilt_contact": angle_uncertainty_deg(e_L, seg2, m),
        "knee_flexion_max": angle_uncertainty_deg(e_L, seg, seg2),
        "trunk_flexion_max": angle_uncertainty_deg(e_L, m, m),
        "shoulder_abduction_impact": angle_uncertainty_deg(e_L, upper, fore),
        "elbow_flexion_impact": angle_uncertainty_deg(e_L, upper, fore),
        "wrist_speed_max": 0.05 * max(1.0, indicators.get("wrist_speed_max", 1.0)),
    }
    return out


# --------------------------------------------------------------------------- #
# 参考（常模）分层
# --------------------------------------------------------------------------- #
def cohort_stats(segments: Sequence[Segment], exclude_subject: str | None = None
                 ) -> dict[str, tuple[float, float]]:
    """留一被试的队列中位数与稳健尺度（每个指标）。

    尺度取 max(1.4826·MAD, 0.5·标准差)：只用 MAD 时，若指标在队列内高度集中，
    尺度会退化到接近 0，稳健 z 分数随之爆炸（所有片段都被判为 elevated）。
    """
    out = {}
    for key in INDICATOR_SPEC:
        vals = [s.indicators[key] for s in segments
                if s.source == "reference" and s.subject != exclude_subject]
        if not vals:
            vals = [s.indicators[key] for s in segments if s.source == "reference"]
        v = np.asarray(vals, dtype=np.float64)
        med = float(np.median(v))
        mad = float(np.median(np.abs(v - med)))
        sd = float(v.std(ddof=1)) if v.size > 1 else 0.0
        scale = max(1.4826 * mad, 0.5 * sd, 1e-3)
        out[key] = (med, scale)
    return out


def robust_z(indicators: dict, stats: dict[str, tuple[float, float]]) -> dict[str, float]:
    return {k: (indicators[k] - stats[k][0]) / stats[k][1] for k in INDICATOR_SPEC}


def reference_stratum(indicators: dict, stats: dict[str, tuple[float, float]]
                      ) -> tuple[str, float]:
    """偏离分层：以群体常模的稳健 z 分数给出技术动作偏离分层与最大 |z|。"""
    z = robust_z(indicators, stats)
    m = max(abs(v) for v in z.values())
    if m > Z_ELEVATED:
        return "elevated", m
    if m > Z_BORDERLINE:
        return "borderline", m
    return "low", m


def cascade_stratum(indicators: dict) -> tuple[str, int]:
    """文献阈值的阈值级联（LESS 风格），返回 (分层, 错误项计数)。"""
    errs = 0
    if indicators["knee_valgus_contact"] > CASCADE_THRESHOLDS["knee_valgus_contact"]:
        errs += 1
    if indicators["knee_flexion_contact"] < CASCADE_THRESHOLDS["knee_flexion_contact"]:
        errs += 1
    if indicators["trunk_flexion_contact"] > CASCADE_THRESHOLDS["trunk_flexion_contact"]:
        errs += 1
    if indicators["shoulder_abduction_impact"] > CASCADE_THRESHOLDS["shoulder_abduction_impact"]:
        errs += 1
    if errs >= 2:
        return "elevated", errs
    if errs == 1:
        return "borderline", errs
    return "low", errs


def analytic_judgeable(indicators: dict, uncertainties: dict) -> tuple[bool, str]:
    """解析式弃权闸门：若任一指标的 95% 区间跨越分层边界，则判不了。

    返回 (可判定, 原因)。这是 Jev 的 noul 接口所要逼近的可解释规则，
    用来检验决策层的弃权是否"有道理"。
    """
    checks = [
        ("knee_valgus_contact", CASCADE_THRESHOLDS["knee_valgus_contact"], "gt"),
        ("knee_flexion_contact", CASCADE_THRESHOLDS["knee_flexion_contact"], "lt"),
        ("trunk_flexion_contact", CASCADE_THRESHOLDS["trunk_flexion_contact"], "gt"),
        ("shoulder_abduction_impact", CASCADE_THRESHOLDS["shoulder_abduction_impact"], "gt"),
    ]
    for key, thr, direction in checks:
        u = uncertainties.get(key, float("nan"))
        if not np.isfinite(u):
            continue
        x = indicators[key]
        lo, hi = x - 1.96 * u, x + 1.96 * u
        if lo <= thr <= hi:
            return False, f"{key} 的 95% 区间 [{lo:.1f},{hi:.1f}] 跨越阈值 {thr:.1f}"
    return True, ""


# --------------------------------------------------------------------------- #
# 评价指标
# --------------------------------------------------------------------------- #
def cohen_kappa(a: Sequence[str], b: Sequence[str]) -> float:
    a, b = list(a), list(b)
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(1 for x, y in zip(a, b) if x == y) / n
    ca = {s: a.count(s) / n for s in set(a)}
    cb = {s: b.count(s) / n for s in set(b)}
    pe = sum(ca.get(s, 0.0) * cb.get(s, 0.0) for s in set(ca) | set(cb))
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def confusion(a: Sequence[str], b: Sequence[str]) -> dict:
    labels = sorted(set(a) | set(b))
    m = {x: {y: 0 for y in labels} for x in labels}
    for x, y in zip(a, b):
        m[x][y] += 1
    return {"labels": labels, "matrix": m}


def macro_f1(a: Sequence[str], b: Sequence[str]) -> float:
    labels = sorted(set(a) | set(b))
    fs = []
    for s in labels:
        tp = sum(1 for x, y in zip(a, b) if x == s and y == s)
        fp = sum(1 for x, y in zip(a, b) if x == s and y != s)
        fn = sum(1 for x, y in zip(a, b) if x != s and y == s)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        fs.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return float(np.mean(fs))


def expected_calibration_error(conf: Sequence[float], correct: Sequence[bool],
                               n_bins: int = 10) -> float:
    c = np.asarray(conf, dtype=np.float64)
    k = np.asarray([bool(x) for x in correct], dtype=np.float64)
    if c.size == 0:
        return float("nan")
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        m = (c > bins[i]) & (c <= bins[i + 1]) if i > 0 else (c >= bins[i]) & (c <= bins[i + 1])
        if m.sum() == 0:
            continue
        ece += m.mean() * abs(c[m].mean() - k[m].mean())
    return float(ece)


def brier_score(conf: Sequence[float], correct: Sequence[bool]) -> float:
    c = np.asarray(conf, dtype=np.float64)
    k = np.asarray([bool(x) for x in correct], dtype=np.float64)
    return float(np.mean((c - k) ** 2)) if c.size else float("nan")


def auroc(scores: Sequence[float], positives: Sequence[bool]) -> float:
    """AUROC（Mann–Whitney U，含并列处理）。"""
    s = np.asarray(scores, dtype=np.float64)
    p = np.asarray([bool(x) for x in positives], dtype=bool)
    n_pos, n_neg = int(p.sum()), int((~p).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s)
    ranks = np.empty(len(s), dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1)
    vals = s[order]
    i = 0
    while i < len(vals):
        j = i
        while j + 1 < len(vals) and vals[j + 1] == vals[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + 1 + j + 1) / 2.0
        i = j + 1
    return float((ranks[p].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def risk_coverage(conf: Sequence[float], correct: Sequence[bool]) -> dict:
    """风险-覆盖曲线：按置信度从高到低逐步纳入。"""
    c = np.asarray(conf, dtype=np.float64)
    k = np.asarray([bool(x) for x in correct], dtype=np.float64)
    if c.size == 0:
        return {"coverage": [], "risk": []}
    order = np.argsort(-c)
    ks = k[order]
    cum_err = np.cumsum(1 - ks)
    cov = (np.arange(len(ks)) + 1) / len(ks)
    risk = cum_err / (np.arange(len(ks)) + 1)
    return {"coverage": cov.tolist(), "risk": risk.tolist(),
            "aurc": float(np.mean(risk))}


def net_benefit(tp: int, fp: int, fn: int, tn: int, prevalence: float,
                pt: float) -> float:
    """决策曲线净获益。"""
    total = tp + fp + fn + tn
    if total == 0 or prevalence <= 0:
        return float("nan")
    sens = tp / (tp + fn) if tp + fn else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    return sens - (1 - sens) * (fpr / pt)
