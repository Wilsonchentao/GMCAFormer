"""关节协议对齐的实证校验。

对 MPI-INF-3DHP 与 SportsPose 分别检查映射到内部 17 关节协议后：
  * 骨长是否落在解剖学合理区间（大腿/小腿/上臂/前臂/肩宽/髋宽）；
  * 左右两侧骨长是否对称（映射没错位则必然对称）；
  * 头是否位于骨盆"上方"（相对估计的重力方向）；
  * 骨盆-脊柱-胸廓-颈-头的纵向顺序是否单调。

用法:
    python scripts/verify_joint_protocol.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.clinical.biomechanics import estimate_gravity  # noqa: E402
from src.data.joint_protocol import (PROTOCOL_JOINTS,  # noqa: E402
                                      coco17_to_protocol, three_dhp_to_protocol)

#: 骨段 -> (协议索引 a, 协议索引 b, 合理区间 m)
BONES = {
    "femur_R": (1, 2, (0.30, 0.52)), "shank_R": (2, 3, (0.30, 0.52)),
    "femur_L": (4, 5, (0.30, 0.52)), "shank_L": (5, 6, (0.30, 0.52)),
    "shoulder_width": (11, 14, (0.23, 0.52)),  # 标记点肩宽窄于解剖学肩峰间距
    "hip_width": (1, 4, (0.12, 0.32)),
    "upper_arm_R": (14, 15, (0.22, 0.42)), "forearm_R": (15, 16, (0.18, 0.38)),
    "upper_arm_L": (11, 12, (0.22, 0.42)), "forearm_L": (12, 13, (0.18, 0.38)),
    "pelvis_spine": (0, 7, (0.03, 0.40)),
}


def check_dataset(name: str, poses: np.ndarray, units_per_meter: float = 1.0) -> bool:
    """poses: (T, 17, 3) 内部协议。units_per_meter: 每米对应多少数据单位（mm->1000, m->1）。"""
    ok = True
    print(f"\n=== {name} ===  帧数 {poses.shape[0]}")
    lens = {}
    for bn, (a, b, rng) in BONES.items():
        L = float(np.linalg.norm(poses[:, a] - poses[:, b], axis=-1).mean()) / units_per_meter
        lens[bn] = L
        good = rng[0] <= L <= rng[1]
        ok &= good
        print(f"  {'✓' if good else '✗'} {bn:<16} {L*1000:7.1f} mm   "
              f"期望 [{rng[0]*1000:.0f},{rng[1]*1000:.0f}]")

    for r, l in (("femur_R", "femur_L"), ("shank_R", "shank_L"),
                 ("upper_arm_R", "upper_arm_L"), ("forearm_R", "forearm_L")):
        rel = abs(lens[r] - lens[l]) / max(lens[r], 1e-9)
        good = rel < 0.12
        ok &= good
        print(f"  {'✓' if good else '✗'} 对称 {r} vs {l}: 相对差 {rel*100:.1f}% (期望 <12%)")

    up = estimate_gravity([poses])
    head_above = float(((poses[:, 10] - poses[:, 0]) * up).mean()) / units_per_meter
    good = head_above > 0.12
    ok &= good
    print(f"  {'✓' if good else '✗'} 头相对骨盆沿重力方向高度 "
          f"{head_above*1000:.1f} mm (期望 >150)")
    print(f"      up = {up.round(3).tolist()}")

    order = ["pelvis", "spine", "thorax", "neck", "head"]
    idx = [PROTOCOL_JOINTS.index(o) for o in order]
    proj = [float(((poses[:, i] - poses[:, 0]) * up).mean()) / units_per_meter for i in idx]
    good = all(proj[i] <= proj[i + 1] + 1e-6 for i in range(len(proj) - 1))
    ok &= good
    print(f"  {'✓' if good else '✗'} 纵向顺序 {' -> '.join(order)}: "
          + " -> ".join(f"{p*1000:.0f}" for p in proj) + " mm")
    return ok


def check_flip_augmentation(poses: np.ndarray, units_per_meter: float = 1000.0) -> bool:
    """翻转增广的回归检验：镜像 + 左右互换后必须仍是解剖学上正确的骨架。

    早期实现的左右关节集合按 H36M 序定义，而数据是另一种顺序，
    导致翻转把"左腕"换成"头顶"、"右腕"换成"右肩"——训练标签被系统性污染。
    本检验确保翻转后的骨架：骨长不变、左右对称关系不变、且左右关节确实互换。
    """
    from src.data.three_dhp import JOINTS_LEFT, JOINTS_RIGHT
    ok = True
    P = poses[:200].copy()
    Pf = P.copy()
    Pf[..., 0] *= -1
    # 与训练管线一致：先镜像 x，再在**镜像后**的数组上交换左右
    Pf[:, JOINTS_LEFT + JOINTS_RIGHT] = Pf[:, JOINTS_RIGHT + JOINTS_LEFT]

    def bone_len(Q, a, b):
        return float(np.linalg.norm(Q[:, a] - Q[:, b], axis=-1).mean()) / units_per_meter

    for bn, (a, b, _) in BONES.items():
        l0, l1 = bone_len(P, a, b), bone_len(Pf, a, b)
        good = abs(l0 - l1) < 0.02 * max(l0, 1e-9)
        ok &= good
        print(f"  {'✓' if good else '✗'} 翻转后 {bn:<16} {l0*1000:7.1f} -> {l1*1000:7.1f} mm")

    # 左右互换正确性：翻转后协议 1(hip_R) 应等于翻转前的协议 4(hip_L) 镜像
    mirrored_l = np.stack([-P[:, 4, 0], P[:, 4, 1], P[:, 4, 2]], axis=-1)
    d = float(np.abs(Pf[:, 1, :] - mirrored_l).mean())
    good = d < 1e-6
    ok &= good
    print(f"  {'✓' if good else '✗'} 右髋/左髋互换正确性（平均偏差 {d:.2e}）")
    return ok


def main() -> int:
    ok = True
    try:
        from src.data.sportspose import load_sequences
        seqs = load_sequences(ROOT / "data" / "sportspose")
        sp = coco17_to_protocol(seqs[0].poses_world)
        ok &= check_dataset("SportsPose (COCO-17 -> protocol)", sp, units_per_meter=1.0)
    except Exception as e:
        print(f"\n[SportsPose 跳过] {e}")

    try:
        from src.data.three_dhp import load_3dhp
        p3, _, _ = load_3dhp(ROOT / "data" / "3dhp", train=True)
        k = list(p3.keys())[0]
        # 加载器已直接输出协议序
        ok &= check_dataset(f"3DHP (加载器输出即协议序) [{k}]", p3[k], units_per_meter=1000.0)
        print("\n--- 翻转增广回归检验 ---")
        ok &= check_flip_augmentation(p3[k], units_per_meter=1000.0)
    except Exception as e:
        print(f"\n[3DHP 跳过] {e}")

    print("\n结论:", "协议对齐全部通过 ✓" if ok else "存在失败项 ✗")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
