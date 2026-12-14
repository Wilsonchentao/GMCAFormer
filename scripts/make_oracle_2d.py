#!/usr/bin/env python3
"""生成"Oracle 2D"：用每条序列的 3D 真值拟合一个 3D→2D 线性投影，作为无噪声 2D 输入。

用途：**2D 质量上限探针**。当前 2D 输入来自 CPN 检测，重投影残差约 2.1 px（见下），
若换成 HRNet/ViTPose 只能把残差压到 ~1 px 量级。本脚本直接构造"与 3D 完全自洽"的
2D（残差≈0），用它训练一个模型，即可回答：

    "把 2D 噪声降到 0，MPJPE 能改善多少？"

如果连 oracle 2D 都换不来明显收益，那么换检测器（方案①）就不值得投入；
如果收益很大，则换 HRNet/ViTPose 有明确上限可争取。

注意：oracle 2D 用到了测试集的 3D 真值，**只能作为上限分析**，不能当作可发表结果。

用法：
    python scripts/make_oracle_2d.py --data-root data/3dhp --out data/3dhp/oracle2d.npz
    # 训练时：python scripts/train_3dhp.py ... --two-d oracle2d
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.three_dhp import load_3dhp  # noqa: E402


def fit_projection(d3: np.ndarray, d2: np.ndarray) -> np.ndarray:
    """逐帧拟合 3D→2D 线性投影（弱透视），返回 (n,4,2) 系数。

    必须逐帧拟合：npz 里的 3D 是 root-relative（骨盆在原点），没有绝对平移，
    用一条序列共享的仿射去拟合绝对 2D 会差出几百像素。
    """
    n = d3.shape[0]
    A = np.concatenate([d3, np.ones((n, 17, 1), dtype=d3.dtype)], axis=-1)  # (n,17,4)
    B = d2[..., :2]                                                        # (n,17,2)
    pinv = np.linalg.pinv(A)                                               # (n,4,17)
    return np.einsum("nkj,njd->nkd", pinv, B).astype(np.float64)           # (n,4,2)


def project(d3: np.ndarray, sol: np.ndarray) -> np.ndarray:
    A = np.concatenate([d3, np.ones(d3.shape[:-1] + (1,), dtype=d3.dtype)], axis=-1)
    return np.einsum("ntj,njk->ntk", A, sol).astype(np.float32)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=str(ROOT / "data" / "3dhp"))
    ap.add_argument("--out", default=str(ROOT / "data" / "3dhp" / "oracle2d.npz"))
    args = ap.parse_args()

    out: dict = {}
    for split, train in (("train", True), ("test", False)):
        p3, p2, _ = load_3dhp(args.data_root, train=train)
        res_raw, res_or = [], []
        for key, d3 in p3.items():
            d2 = p2[key]
            sol = fit_projection(d3, d2)
            proj = project(d3, sol)
            raw_px = np.sqrt(((d2[..., :2] - proj) ** 2).mean()) * 1024
            res_raw.append(raw_px)
            out[key] = proj
        print(f"[{split}] 序列 {len(p3)} | 原 2D 对拟合投影的残差 "
              f"mean {np.mean(res_raw):.2f} px（即检测噪声量级）")
        del res_or

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, data=np.array(out, dtype=object))
    print(f"-> {out_path}（{out_path.stat().st_size / 1e6:.1f} MB，"
          f"{len(out)} 条序列，键与原 npz 一致）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
