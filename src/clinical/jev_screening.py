"""Jev 风格闭合选项决策层在筛查链路中的封装。

三种接口各承担一个明确职责：

  choice  由派生指标 -> 风险分层（闭合选项集 {low, borderline, elevated}）
  noul    该片段是否**可判定**（不可判定 -> 弃权，不给分层）
  score   偏离严重度分级（0..3），用于选择性预测的风险-覆盖分析

关键设计：**选项集与边界说明即知识载体**（option_defs）。阈值、适用条件、"何时不该判"
的规则全部写在那里；改写它们即可改变决策行为，无需重新标注、无需重训——这一点由
scripts/jev_editability.py 与本模块的 editability 实验共同验证。

上下文里同时给出每个指标的**不确定度**（由骨长自洽性经论文第 6 节的
Δθ ≈ √2·e/L 反推），使 noul 弃权成为"不确定性感知的弃权"而非任意拒绝。
"""

from __future__ import annotations

import json
from typing import Sequence

import numpy as np

from src.clinical.screening import (CASCADE_THRESHOLDS, INDICATOR_SPEC, STRATA,
                                    Segment)

#: 分层选项的边界说明（**知识载体**：改写此处即改写决策行为）
STRATUM_OPTION_DEFS = {
    "low": (
        "No screening indicator exceeds its boundary: knee valgus at contact "
        f"<= {CASCADE_THRESHOLDS['knee_valgus_contact']:.0f} deg, knee flexion at contact "
        f">= {CASCADE_THRESHOLDS['knee_flexion_contact']:.0f} deg, trunk flexion at contact "
        f"<= {CASCADE_THRESHOLDS['trunk_flexion_contact']:.0f} deg, shoulder abduction at impact "
        f"<= {CASCADE_THRESHOLDS['shoulder_abduction_impact']:.0f} deg."
    ),
    "borderline": (
        "Exactly one screening indicator exceeds its boundary, or one indicator's 95% "
        "interval touches its boundary (the value is compatible with either side)."
    ),
    "elevated": (
        "Two or more screening indicators exceed their boundaries."
    ),
}

#: noul 的边界说明：何时**不该**给分层。质控阈值由数据驱动（见 scripts/screening_decision.py），
#: 默认值在下方被 QC_BONE_CV_LIMIT 覆盖。
QC_BONE_CV_LIMIT = 0.08

JUDGEABLE_OPTION_DEFS = {
    "YES": (
        "A screening stratum can be defended: the sequence contains an interior "
        "landing/impact event, geometric self-consistency is acceptable, and no "
        "indicator's 95% interval straddles its boundary."
    ),
    "NO": (
        "No screening stratum can be defended: the event lies at a sequence boundary, "
        "or geometric self-consistency indicates an unreliable reconstruction, "
        "or an indicator's 95% interval straddles its decision boundary. "
        "In these cases the correct output is to abstain, not to guess."
    ),
}


def judgeable_option_defs(bone_cv_limit: float | None = None) -> dict:
    """构造带**数据驱动质控阈值**的 noul 边界说明。

    bone_cv_limit：几何自洽性上限（骨长相对标准差）。该阈值由参考运动学的
    bone_cv 分布导出（例如其中位数的 3 倍并设下限），而不是拍脑袋的常数——
    这正是"选项集承载知识"的一个实例：阈值本身是可修订的接口知识。
    """
    lim = QC_BONE_CV_LIMIT if bone_cv_limit is None else float(bone_cv_limit)
    return {
        "YES": (f"A screening stratum can be defended: the sequence contains an "
                f"interior landing/impact event, geometric self-consistency is "
                f"acceptable (bone_cv <= {lim:.3f}), and no indicator's 95% interval "
                f"straddles its boundary."),
        "NO": (f"No screening stratum can be defended: the event lies at a sequence "
               f"boundary, or geometric self-consistency indicates an unreliable "
               f"reconstruction (bone_cv > {lim:.3f}), or an indicator's 95% interval "
               f"straddles its decision boundary. In these cases the correct output "
               f"is to abstain, not to guess."),
    }

#: score 接口的等级定义
SEVERITY_LEVELS = ("0: no deviation", "1: mild", "2: marked", "3: severe")
SEVERITY_OPTION_DEFS = {lv: f"Deviation severity level {lv}." for lv in SEVERITY_LEVELS}


def build_context(seg: Segment, with_uncertainty: bool = True) -> str:
    """把指标与不确定度渲染成决策上下文。"""
    lines = ["MEASURED SCREENING INDICATORS (reference kinematics, ISB convention):"]
    for key, (name, unit, _) in INDICATOR_SPEC.items():
        v = seg.indicators[key]
        u = seg.uncertainties.get(key, float("nan"))
        if with_uncertainty and u is not None and u == u:
            lines.append(f"- {name}: {v:.1f} {unit} (95% half-width +/- {u:.1f} {unit})")
        else:
            lines.append(f"- {name}: {v:.1f} {unit}")
    q = seg.quality
    lines += [
        "",
        "MEASUREMENT QUALITY (computable without reference truth):",
        f"- bone-length self-consistency (bone_cv): {q['bone_cv']:.4f}",
        f"- mean bone length: {q['mean_bone_len']:.3f} m",
        f"- event at interior of sequence: contact={q['contact_interior']}, "
        f"impact={q['impact_interior']}",
        f"- frames: {q['n_frames']}",
        "",
        f"ACTIVITY: {seg.activity} | SETTING: {seg.setting}",
    ]
    return "\n".join(lines)


def jev_stratum(client, seg: Segment, option_defs: dict | None = None,
                with_uncertainty: bool = True) -> dict:
    """choice 接口：指标 -> 分层。"""
    d = client.choice(
        question=(
            "Assign this movement segment to one screening stratum using the indicator "
            "values and the stated boundaries. If an indicator's 95% interval straddles "
            "its boundary, treat that indicator as uncertain and rely on the others."
        ),
        context=build_context(seg, with_uncertainty=with_uncertainty),
        options=list(STRATA),
        option_defs=option_defs or STRATUM_OPTION_DEFS,
    )
    return d.to_dict()


def jev_judgeable(client, seg: Segment, option_defs: dict | None = None,
                  with_uncertainty: bool = True) -> dict:
    """noul 接口：该片段是否可判定（不可判定 -> 弃权）。"""
    d = client.noul(
        question=(
            "Can a screening stratum be defended for this segment? Answer NO if the "
            "measurement is not reliable enough to assign a stratum."
        ),
        context=build_context(seg, with_uncertainty=with_uncertainty),
        option_defs=option_defs or JUDGEABLE_OPTION_DEFS,
    )
    return d.to_dict()


def jev_severity(client, seg: Segment, option_defs: dict | None = None,
                 with_uncertainty: bool = True) -> dict:
    """score 接口：偏离严重度分级。"""
    d = client.score(
        question="Grade the severity of the movement deviation for this segment.",
        context=build_context(seg, with_uncertainty=with_uncertainty),
        levels=list(SEVERITY_LEVELS),
        option_defs=option_defs or SEVERITY_OPTION_DEFS,
    )
    return d.to_dict()


def run_decision_layer(client, segments: Sequence[Segment], workers: int = 8,
                       calls: Sequence[str] = ("choice", "noul", "score")) -> list[dict]:
    """对一批片段并发执行三种决策，返回逐片段结果。"""
    fns = {"choice": jev_stratum, "noul": jev_judgeable, "score": jev_severity}
    results: list[dict] = [{} for _ in segments]
    for name in calls:
        fn = fns[name]
        outs = client.batch(lambda s: fn(client, s), segments, workers=workers, desc=name)
        for r, o in zip(results, outs):
            r[name] = o
    return results


def dump_results(path, meta: dict, results: list[dict], segments: Sequence[Segment]) -> None:
    """把决策结果落盘（含上下文，便于复核与审计）。"""
    payload = {"meta": meta, "segments": []}
    for seg, res in zip(segments, results):
        payload["segments"].append({
            "key": seg.key,
            "source": seg.source,
            "activity": seg.activity,
            "indicators": seg.indicators,
            "uncertainties": seg.uncertainties,
            "quality": {k: v for k, v in seg.quality.items()
                        if k != "bone_cv_per_frame"},
            "decisions": res,
        })
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, default=float)
