#!/usr/bin/env python3
"""Fig. 9 三行真实 RGB 骨架对照（本地合成，0 次推理）。

数据
----
* 3D 坐标：`final/dumps/{base90_s0,SE_matched_nobias90_s0,jb90_s0}_vnext2_fp32.npz`
  （正式预测，FP32 + flip TTA，只读取已有数组）
* 2D 真值：`data/data_test_3dhp.npz` 的实际模型输入（协议序、归一化），
  逆归一化回原始像素；并与官方 `annot2`（h5py 读取）逐点对账
* RGB：3DHP 官方测试集原始帧（本地，`LOCAL_ONLY`）

口径
----
* 每行 5 列：RGB+GT2D | No bias | MixSTE-Matched | GMCAFormer-Full | 3D GT
* 同一行所有 3D 面板共用：同一 root 对齐、同一正交视角、同一尺度、
  同一坐标轴转换 (x, z, -y)；禁止逐面板旋转/缩放
* 误差线 = 真实 3D 误差向量的二维投影；标注数值 = 真实 3D 欧氏误差 (mm)
* 前两行标注“基准远端（腕/踝）误差最大两处”；第三行标注
  “Full 相对基准误差增加最大两处”；跨列同一关节

输出（`supplement/03_pose_data` + `supplement/05_figures`）
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]   # 发布版：去除硬编码绝对路径
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

import viz_common as VC  # noqa: E402

DUMPS = ROOT / "prediction_dumps"            # 需自备 vnext2 dump（未随仓库发布）
RGB_ROOT = ROOT / "data/raw/3dhp_official/mpi_inf_3dhp_test_set"
SUP = ROOT / "experiments/final_viz_v2/supplement"
OUT_DATA = SUP / "03_pose_data"
OUT_FIG = SUP / "05_figures"

MODELS = [("nobias", "base90_s0", "No bias"),
          ("matched", "SE_matched_nobias90_s0", "MixSTE-Matched"),
          ("full", "jb90_s0", "GMCAFormer-Full")]
BASELINE = "nobias"

#: 原始帧号 → 官方候选文件名（实际以文件存在性核验，不臆造）
CASES = [
    {"seq": "TS1", "frame": 0, "role": "large improvement",
     "expect_mpjpe": {"nobias": 36.36, "matched": 43.27, "full": 26.65}},
    {"seq": "TS1", "frame": 2420, "role": "near median improvement of this sequence",
     "expect_mpjpe": {"nobias": 12.20, "matched": 19.48, "full": 9.99}},
    {"seq": "TS1", "frame": 3600, "role": "degradation",
     "expect_mpjpe": {"nobias": 5.42, "matched": 19.58, "full": 9.29}},
]

DISTAL = [6, 3, 13, 16]          # 踝 / 腕（协议序）
AZ, EL = 28.0, 12.0              # 固定正交视角（度）
COL_L, COL_R, COL_T = "#1f6fb4", "#c8462f", "#4a4a4a"


# ------------------------------------------------------------------ 3D 投影
def to_display(xyz: np.ndarray) -> np.ndarray:
    """(x, y, z) -> (X, Y, Z) = (x, z, -y)。所有面板统一使用。"""
    xyz = np.asarray(xyz, float)
    return np.stack([xyz[..., 0], xyz[..., 2], -xyz[..., 1]], axis=-1)


def project(xyz: np.ndarray) -> np.ndarray:
    """固定正交投影：显示坐标 T=(x, z, -y)，T 的第 3 分量为竖直向上。

    实测（TS1 帧 0）：头 y≈-554 mm、踝 y≈+800 mm，故 3DHP 的 **-y 为向上**；
    z 的离散度最小（std≈113 mm），是景深轴。因此：
    u = T0·cosA + T1·sinA（前向水平轴），depth = -T0·sinA + T1·cosA，
    v = T2·cosE - depth·sinE（竖直轴）。
    """
    P = to_display(xyz)
    a, e = np.deg2rad(AZ), np.deg2rad(EL)
    X, Z, UP = P[..., 0], P[..., 1], P[..., 2]
    u = X * np.cos(a) + Z * np.sin(a)
    depth = -X * np.sin(a) + Z * np.cos(a)
    v = UP * np.cos(e) - depth * np.sin(e)
    return np.stack([u, v], axis=-1)


def skeleton_color(child: int, parent: int) -> str:
    if child in VC.LEFT_IDS or parent in VC.LEFT_IDS:
        return COL_L
    if child in VC.RIGHT_IDS or parent in VC.RIGHT_IDS:
        return COL_R
    return COL_T


# ------------------------------------------------------------------ 数据
def dump_index(run: str) -> dict:
    d = np.load(DUMPS / f"{run}_vnext2_fp32.npz", allow_pickle=True)
    idx = {(str(s), int(st)): i for i, (s, st) in enumerate(zip(d["seq"], d["start"]))}
    return {"npz": d, "idx": idx}


def get_frame(di: dict, seq: str, frame: int) -> dict:
    win = VC.window_of(frame)
    i = di["idx"][(seq, win["window_start"])]
    pos = win["pos_in_window"]
    nz = di["npz"]
    return {"gt": nz["target"][i, pos].astype(np.float64),
            "pred": nz["pred"][i, pos].astype(np.float64),
            "eval_mask": bool(nz["eval_mask"][i, pos]),
            "ann_valid": bool(nz["ann_valid"][i, pos]),
            "window_index": win["window_index"], "pos_in_window": pos,
            "window_start": win["window_start"]}


def load_gt2d_pixel(seq: str) -> tuple[np.ndarray, dict]:
    """实际模型输入的 2D（协议序、归一化）→ 原始像素；并与官方 annot2 对账。"""
    from src.data.joint_protocol import three_dhp_to_protocol as _to_protocol  # noqa: PLC0415
    from src.data.three_dhp import load_3dhp  # noqa: PLC0415

    # 测试集 npz 位于 `data/3dhp/`（官方原始 RGB 在 `data/raw/3dhp_official/`，路径不同）
    _p3, p2, _v = load_3dhp(ROOT / "data/3dhp", train=False)
    norm = np.asarray(p2[seq], np.float64)[:, :, :2]
    pix = VC.invert_screen_normalization(norm, seq)
    check = {"source": "data_test_3dhp.npz 实际输入 → 逆归一化", "seq": seq}
    mat = RGB_ROOT / seq / "annot_data.mat"
    if mat.exists():
        import h5py  # noqa: PLC0415
        with h5py.File(mat, "r") as f:
            a2 = np.asarray(f["annot2"])          # (N,1,17,2) 官方序、像素
        official = np.concatenate([_to_protocol(a2[n, 0])[:, :2][None] for n in range(a2.shape[0])],
                                  axis=0)
        diff = np.abs(pix - official)
        check.update({"official_annot2_shape": list(a2.shape),
                      "annot2_max_abs_diff_px": float(diff.max()),
                      "annot2_mean_abs_diff_px": float(diff.mean()),
                      "annot2_consistent": bool(diff.max() < 1e-3),
                      "frames_compared": int(a2.shape[0])})
    else:
        check["annot2_consistent"] = "BLOCKED(mat missing)"
    return pix, check


def rgb_frame(seq: str, frame: int) -> dict:
    p = RGB_ROOT / seq / "imageSequence" / f"img_{frame + 1:06d}.jpg"
    assert p.exists(), f"缺 RGB：{p}"
    return {"path": str(p.relative_to(ROOT)), "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            "official_name": p.name}


# ------------------------------------------------------------------ 绘图
def draw_case(ax_row, case: dict, payload: dict, gt2d_px: np.ndarray,
              use_rgb: bool = True) -> dict:
    import matplotlib.pyplot as plt  # noqa: PLC0415
    from matplotlib.lines import Line2D  # noqa: PLC0415

    frame = case["frame"]
    gt = payload["gt"]
    annot = payload["annot"]
    view = payload["view"]
    out = {}

    # ---- 列 0：RGB + GT 2D（或 RGB 不可外发时退化为 2D-only 预览）
    ax = ax_row[0]
    from matplotlib.image import imread  # noqa: PLC0415
    xy = gt2d_px[frame].copy()
    if use_rgb:
        img = imread(ROOT / payload["rgb"]["path"])
        H, W = img.shape[:2]
        xy[:, 0] = np.clip(xy[:, 0], 0, W - 1)
        xy[:, 1] = np.clip(xy[:, 1], 0, H - 1)
        lo, hi = xy.min(0), xy.max(0)
        pad = 0.14 * max(hi - lo)
        x0, y0 = np.maximum(lo - pad, 0).astype(int)
        x1, y1 = np.minimum(hi + pad, [W - 1, H - 1]).astype(int)
        out["crop_box_px"] = {"x0": int(x0), "y0": int(y0), "x1": int(x1), "y1": int(y1)}
        ax.imshow(img[y0:y1, x0:x1])
        ax.plot([xy[c, 0] - x0 for c, p in VC.EDGES],
                [xy[c, 1] - y0 for c, p in VC.EDGES], alpha=0.0)   # 保持轴范围
        for c, p in VC.EDGES:
            ax.plot([xy[c, 0] - x0, xy[p, 0] - x0], [xy[c, 1] - y0, xy[p, 1] - y0],
                    color=skeleton_color(c, p), lw=1.6, alpha=0.95, solid_capstyle="round")
        ax.scatter(xy[:, 0] - x0, xy[:, 1] - y0, s=6, c="white", edgecolors="#111111",
                   linewidths=0.5, zorder=5)
        ax.set_title("RGB + GT 2D", fontsize=8)
        out["rgb_display"] = {"crop": out["crop_box_px"], "image_size": [W, H],
                              "note": "裁剪用于版面，未做几何 warp；坐标变换为平移裁剪"}
    else:
        H, W = 2048, 2048
        lo, hi = xy.min(0), xy.max(0)
        pad = 0.10 * max(hi - lo)
        ax.set_xlim(lo[0] - pad, hi[0] + pad)
        ax.set_ylim(hi[1] + pad, lo[1] - pad)          # 图像 y 向下
        for c, p in VC.EDGES:
            ax.plot([xy[c, 0], xy[p, 0]], [xy[c, 1], xy[p, 1]],
                    color=skeleton_color(c, p), lw=1.6, solid_capstyle="round")
        ax.scatter(xy[:, 0], xy[:, 1], s=6, c="white", edgecolors="#111111",
                   linewidths=0.5, zorder=5)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_aspect("equal", adjustable="box")
        ax.set_title("2D GT keypoints (RGB withheld)", fontsize=8)
        out["crop_box_px"] = {"note": "no RGB in this build"}
        out["rgb_display"] = {"mode": "NO_RGB_PREVIEW",
                              "note": "RGB 受数据集许可限制，外发预览版不含像素"}

    # ---- 列 1–3：各模型 3D
    for k, (mid, _run, label) in enumerate(MODELS):
        ax = ax_row[k + 1]
        pred = payload["pred"][mid]
        p2 = project(VC.root_align(pred))
        g2 = project(VC.root_align(gt))
        _draw_skeleton(ax, p2)
        _draw_gt(ax, g2)
        _draw_errors(ax, p2, g2, annot, payload["err"][mid])
        ax.set_title(f"{label}\nMPJPE {payload['mpjpe'][mid]:.2f} mm", fontsize=8)
        _finish_ax(ax, view)

    # ---- 列 4：3D GT
    ax = ax_row[4]
    g2 = project(VC.root_align(gt))
    _draw_gt(ax, g2, solid=True)
    for j in annot:
        ax.scatter(*g2[j], s=16, facecolors="none", edgecolors="#111111", linewidths=0.7, zorder=6)
        ax.annotate(VC.JOINT_DISPLAY[VC.JOINT_NAMES[j]], g2[j], textcoords="offset points",
                    xytext=(4, 3), fontsize=5.5, color="#111111",
                    bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.75))
    ax.set_title("3D GT (root aligned)", fontsize=8)
    _finish_ax(ax, view)

    out["view"] = view
    out["annotated_joints"] = [VC.JOINT_NAMES[j] for j in annot]
    return out


def _draw_skeleton(ax, P2) -> None:
    for c, p in VC.EDGES:
        ax.plot([P2[c, 0], P2[p, 0]], [P2[c, 1], P2[p, 1]],
                color=skeleton_color(c, p), lw=1.7, solid_capstyle="round", zorder=3)
    ax.scatter(P2[:, 0], P2[:, 1], s=7, c="white", edgecolors="#111111", linewidths=0.5, zorder=4)


def _draw_gt(ax, G2, solid: bool = False) -> None:
    for c, p in VC.EDGES:
        ax.plot([G2[c, 0], G2[p, 0]], [G2[c, 1], G2[p, 1]], color="#8a8a8a", lw=1.1,
                ls="-" if solid else (0, (3, 2)), zorder=2)


def _draw_errors(ax, P2, G2, annot, err) -> None:
    for j in annot:
        ax.plot([G2[j, 0], P2[j, 0]], [G2[j, 1], P2[j, 1]], color="#111111", lw=1.0, zorder=6)
        ax.scatter(*P2[j], s=14, c="#111111", zorder=7)
        ax.annotate(f"{VC.JOINT_DISPLAY[VC.JOINT_NAMES[j]]}\n3D err {err[j]:.1f} mm",
                    P2[j], textcoords="offset points", xytext=(5, -2), fontsize=5.2,
                    color="#111111", bbox=dict(boxstyle="round,pad=0.12", fc="white",
                                               ec="none", alpha=0.8), zorder=8)


def _finish_ax(ax, view: dict) -> None:
    (u0, u1), (v0, v1) = view["u"], view["v"]
    ax.set_xlim(u0, u1); ax.set_ylim(v0, v1)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("#dddddd")


def view_of(arrays: list[np.ndarray]) -> dict:
    P = np.concatenate([project(VC.root_align(a)).reshape(-1, 2) for a in arrays], axis=0)
    c = (P.min(0) + P.max(0)) / 2.0
    half = float(np.max(P.max(0) - P.min(0))) * 0.60 + 1e-6
    return {"u": [float(c[0] - half), float(c[0] + half)],
            "v": [float(c[1] - half), float(c[1] + half)],
            "azimuth_deg": AZ, "elevation_deg": EL, "projection": "orthographic",
            "axis_map": "display = (x, z, -y) → u = X cosA + Z sinA, v = Y cosE - depth sinE"}


# ------------------------------------------------------------------ 主流程
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dpi", type=int, default=400)
    ap.add_argument("--no-rgb", action="store_true",
                    help="不含像素的外发预览版（第 1 列退化为 2D GT 骨架）")
    args = ap.parse_args()

    OUT_DATA.mkdir(parents=True, exist_ok=True)
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    idx = {run: dump_index(run) for _m, run, _l in MODELS}
    gt2d, annot2_check = load_gt2d_pixel("TS1")

    import matplotlib  # noqa: PLC0415
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    fig, axes = plt.subplots(len(CASES), 5, figsize=(16.2, 3.55 * len(CASES)),
                             gridspec_kw={"width_ratios": [1.12, 1, 1, 1, 1]})
    store = {"case_id": [], "seq": [], "frame": []}
    rows_metrics, rows_joint, qa = [], [], []

    for ci, case in enumerate(CASES):
        f = case["frame"]
        g = get_frame(idx[MODELS[0][1]], case["seq"], f)
        payload = {"gt": g["gt"], "pred": {}, "err": {}, "mpjpe": {}, "view": None}
        for mid, run, _label in MODELS:
            fr = get_frame(idx[run], case["seq"], f)
            assert fr["eval_mask"] and fr["ann_valid"], (run, f)
            payload["pred"][mid] = fr["pred"]
            payload["err"][mid] = VC.joint_errors_mm(fr["pred"], fr["gt"])
            payload["mpjpe"][mid] = VC.frame_mpjpe_mm(fr["pred"], fr["gt"])
            payload.setdefault("signed", {})[mid] = VC.joint_delta(fr["pred"], fr["gt"])

        # 逐帧 MPJPE 与既定预期对账（保留两位）
        chk = {k: round(float(payload["mpjpe"][k]), 2) for k, *_ in MODELS}
        ok = all(abs(chk[k] - case["expect_mpjpe"][k]) <= 0.005 for k in chk)
        qa.append({"case": f"{case['seq']}:{f}", "recomputed": chk,
                   "expected": case["expect_mpjpe"], "match_2dp": ok})

        # 标注关节：前两行按基准远端误差；第三行按 Full 相对基准的增量
        if case["role"].startswith("degradation"):
            inc = payload["err"]["full"] - payload["err"][BASELINE]
            cand = sorted(DISTAL, key=lambda j: -inc[j])
        else:
            cand = sorted(DISTAL, key=lambda j: -payload["err"][BASELINE][j])
        annot = sorted(cand[:2])

        payload["rgb"] = rgb_frame(case["seq"], f)
        payload["view"] = view_of([payload["gt"]] + [payload["pred"][m] for m, *_ in MODELS])
        payload["annot"] = annot
        meta = draw_case(axes[ci], case, payload, gt2d, use_rgb=not args.no_rgb)

        base_mpjpe = payload["mpjpe"][BASELINE]
        rows_metrics.append({
            "case_id": f"C{ci + 1}", "sequence": case["seq"], "frame_index": f,
            "role": case["role"], "rgb_official_name": payload["rgb"]["official_name"],
            "rgb_sha256": payload["rgb"]["sha256"],
            "mpjpe_nobias_mm": f"{payload['mpjpe']['nobias']:.4f}",
            "mpjpe_matched_mm": f"{payload['mpjpe']['matched']:.4f}",
            "mpjpe_full_mm": f"{payload['mpjpe']['full']:.4f}",
            "delta_full_minus_nobias_mm": f"{payload['mpjpe']['full'] - base_mpjpe:+.4f}",
            "annotated_joints": "|".join(meta["annotated_joints"]),
            "crop_box": json.dumps(meta["crop_box_px"]),
            "window_index": g["window_index"], "pos_in_window": g["pos_in_window"],
        })
        for mid, _run, _l in MODELS:
            for j in range(17):
                rows_joint.append({
                    "case_id": f"C{ci + 1}", "model": mid, "joint_id": j,
                    "joint_name": VC.JOINT_NAMES[j],
                    "err_mm": f"{payload['err'][mid][j]:.4f}",
                    "signed_dx_mm": f"{payload['signed'][mid][j, 0]:+.4f}",
                    "signed_dy_mm": f"{payload['signed'][mid][j, 1]:+.4f}",
                    "signed_dz_mm": f"{payload['signed'][mid][j, 2]:+.4f}",
                    "annotated": int(j in annot),
                })
        store["case_id"].append(f"C{ci + 1}")
        store["seq"].append(case["seq"])
        store["frame"].append(f)
        store["gt_3d_mm"] = store.get("gt_3d_mm", []) + [payload["gt"]]
        for mid, _run, _l in MODELS:
            store.setdefault(f"pred_{mid}_3d_mm", []).append(payload["pred"][mid])

    fig.subplots_adjust(left=0.012, right=0.995, top=0.90, bottom=0.02, wspace=0.03, hspace=0.18)
    first_col = "2D GT only (RGB withheld)" if args.no_rgb else "RGB+GT 2D"
    fig.suptitle("Fig. 9  Qualitative comparison on MPI-INF-3DHP (seed 0, FP32 + flip TTA)\n"
                 f"columns: {first_col} | No bias | MixSTE-Matched | GMCAFormer-Full | 3D GT"
                 "   ·   gray dashed = GT 3D   ·   error bars = 2D projection of true 3D error vectors",
                 fontsize=9.5)
    stem = "Fig09_QualitativePose_noRGB" if args.no_rgb else "Fig09_QualitativePose"
    for ext in ("pdf", "svg", "png"):
        fig.savefig(OUT_FIG / f"{stem}.{ext}", dpi=args.dpi,
                    bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # ---------------- 落盘
    np.savez_compressed(OUT_DATA / "three_case_coordinates.npz",
                        **{k: np.asarray(v) for k, v in store.items()},
                        gt2d_pixel_TS1=gt2d.astype(np.float32),
                        joint_names=np.array(VC.JOINT_NAMES))
    with (OUT_DATA / "POSE_CASE_INDEX.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows_metrics[0]))
        w.writeheader(); w.writerows(rows_metrics)
    with (OUT_DATA / "PER_JOINT_ERRORS.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows_joint[0]))
        w.writeheader(); w.writerows(rows_joint)
    (OUT_DATA / "FRAME_METRIC_CHECK.json").write_text(
        json.dumps({"cases": qa, "rule": "逐帧 MPJPE = mean_j ||root_align(pred)-root_align(gt)||₂，"
                                         "保留两位小数与既定值比对（容差 0.005）"}, ensure_ascii=False,
                   indent=2), encoding="utf-8")
    (OUT_DATA / "ANNOT2_CONSISTENCY.json").write_text(
        json.dumps(annot2_check, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT_DATA / "skeleton.json").write_text(json.dumps(VC.skeleton_dict(), ensure_ascii=False,
                                                      indent=2), encoding="utf-8")
    (OUT_DATA / "render_config.json").write_text(json.dumps({
        "models": [{"id": m, "run": r, "label": l, "seed": 0} for m, r, l in MODELS],
        "baseline": BASELINE,
        "cases": [{k: c[k] for k in ("seq", "frame", "role")} for c in CASES],
        "view": "per row: identical center/scale for GT and all 3 models",
        "azimuth_deg": AZ, "elevation_deg": EL,
        "colors": {"left": COL_L, "right": COL_R, "torso": COL_T, "gt": "#8a8a8a"},
        "error_bar_semantics": "line from GT to prediction on screen = 2D projection of the "
                               "true 3D error vector; printed number is the 3D Euclidean error (mm)",
        "forbidden": ["per-panel rotation/scale", "Procrustes on displayed coords",
                      "projecting 3D predictions onto RGB as if they were 2D inputs"],
        "image_size_px": [2048, 2048],
        "dpi": args.dpi,
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    ok_all = all(q["match_2dp"] for q in qa)
    qa_md = "\n".join([
        "# Fig. 9 数据 QA", "",
        f"- 三帧逐帧 MPJPE 与既定值两位小数一致：**{'PASS' if ok_all else 'FAIL'}**",
        f"- 官方 annot2 对账：**{annot2_check.get('annot2_consistent')}**"
        f"（max|Δ| {annot2_check.get('annot2_max_abs_diff_px')} px）",
        "- 每行 5 列；同一行 3D 面板共用同一 root 对齐 / 视角 / 尺度 / 轴变换",
        "- RGB 为本地真实帧，未参与任何指标计算；列 0 的骨架是 GT 2D，不是 3D 投影",
        "- 本图不是全测试集代表性抽样：三例分别为大改善 / 该序列中位改善 / 退化",
        "- 图像像素与派生图仅本地保存（LOCAL_ONLY），不外发"])
    (OUT_DATA / "QA.md").write_text(qa_md, encoding="utf-8")

    print(json.dumps({"qa": qa, "annot2": annot2_check.get("annot2_consistent"),
                      "build": "noRGB" if args.no_rgb else "withRGB",
                      "fig": str(OUT_FIG / f"{stem}.png")}, ensure_ascii=False, indent=2))
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
