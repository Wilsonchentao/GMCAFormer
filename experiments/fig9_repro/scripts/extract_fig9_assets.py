#!/usr/bin/env python3
"""Fig. 9 原始资产提取：三例 × 六模型 × 全套坐标/裁剪/图像索引 + 初步核验图。

边界
----
* 0 次训练、0 次 GPU 推理：仅读取 vnext2 FP32+flipTTA 正式 dump 与官方标注；
* 不重筛案例、不改数值：任何差异只报告，不修补；
* **不外发 RGB 像素**：MPI-INF-3DHP `license.txt` 明确禁止再分发数据集及其派生件，
  故像素只写本地目录 `_LOCAL_ONLY_RGB/`，压缩包内仅留路径/哈希/裁剪参数与可复跑脚本。

产物
----
`experiments/fig9_raw_assets/GMCAFormer_Fig09_Raw_Assets_FINAL/`（可外发）
`experiments/fig9_raw_assets/_LOCAL_ONLY_RGB/`（仅本地，含真实像素）
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]   # 发布版：去除硬编码绝对路径
sys.path.insert(0, str(ROOT))

from src.data.joint_protocol import three_dhp_to_protocol as to_protocol  # noqa: E402

OUT = ROOT / "experiments/fig9_raw_assets"
PKG = OUT / "GMCAFormer_Fig09_Raw_Assets_FINAL"
LOCAL = OUT / "_LOCAL_ONLY_RGB"
DUMPS = ROOT / "prediction_dumps"            # 需自备 vnext2 dump（未随仓库发布）
RGB_ROOT = ROOT / "data/raw/3dhp_official/mpi_inf_3dhp_test_set"
RGB_MAP = ROOT / "experiments/final_viz_v2/rgb_audit/RGB_FRAME_MAP.csv"
LICENSE_TXT = ROOT / "data/raw/_official_tool/mpi_inf_3dhp/license.txt"
SCRIPTS = ROOT / "experiments/final_viz_v2/scripts"

CHUNK = 81
ROOT_ID = 0
IMAGE_SIZES = {s: ((1920, 1080) if s in ("TS5", "TS6") else (2048, 2048))
               for s in ("TS1", "TS2", "TS3", "TS4", "TS5", "TS6")}

PROTO_NAMES = ["pelvis", "hip_R", "knee_R", "ankle_R", "hip_L", "knee_L", "ankle_L",
               "spine", "thorax", "neck", "head",
               "sho_L", "elb_L", "wri_L", "sho_R", "elb_R", "wri_R"]
PARENTS = (-1, 0, 1, 2, 0, 4, 5, 0, 7, 8, 9, 8, 11, 12, 8, 14, 15)
LEFT_IDS = [11, 12, 13, 4, 5, 6]
RIGHT_IDS = [14, 15, 16, 1, 2, 3]

#: MPI-INF-3DHP 官方（置换前）关节序与名称
OFFICIAL_NAMES = ["head_top", "neck", "right_shoulder", "right_elbow", "right_wrist",
                  "left_shoulder", "left_elbow", "left_wrist",
                  "right_hip", "right_knee", "right_ankle",
                  "left_hip", "left_knee", "left_ankle", "pelvis", "spine", "head"]
NATIVE_TO_PROTO = {14: 0, 8: 1, 9: 2, 10: 3, 11: 4, 12: 5, 13: 6,
                   15: 7, 1: 9, 16: 10, 5: 11, 6: 12, 7: 13, 2: 14, 3: 15, 4: 16}

MODELS = [
    ("nobias", "base90_s0", "No bias", "core"),
    ("mixste_matched", "SE_matched_nobias90_s0", "MixSTE-Matched", "core"),
    ("gmcaformer_full", "jb90_s0", "GMCAFormer-Full", "core"),
    ("frozen", "SD_frozen90_s0", "GMCAFormer-Frozen", "extra"),
    ("shared", "SD_shared90_s0", "GMCAFormer-Shared", "extra"),
    ("mixste_matched_graph", "SE_matched_graph90_s0", "MixSTE-Matched + Graph", "extra"),
]

CASES = [
    {"dir": "TS1_Frame0000", "seq": "TS1", "frame": 0, "role": "large improvement",
     "expect": {"nobias": 36.36, "mixste_matched": 43.27, "gmcaformer_full": 26.65}},
    {"dir": "TS1_Frame2420", "seq": "TS1", "frame": 2420,
     "role": "near median improvement of this sequence",
     "expect": {"nobias": 12.20, "mixste_matched": 19.48, "gmcaformer_full": 9.99}},
    {"dir": "TS1_Frame3600", "seq": "TS1", "frame": 3600, "role": "degradation",
     "expect": {"nobias": 5.42, "mixste_matched": 19.58, "gmcaformer_full": 9.29}},
]

CROP_PAD = 0.14
AZ, EL = 28.0, 12.0
COL_L, COL_R, COL_T = "#1f6fb4", "#c8462f", "#4a4a4a"


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ------------------------------------------------------------------ 基础几何
def root_align(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.float64)
    return x - x[..., ROOT_ID:ROOT_ID + 1, :]


def joint_errors(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    return np.linalg.norm(root_align(pred) - root_align(gt), axis=-1)


def mpjpe(pred: np.ndarray, gt: np.ndarray) -> float:
    return float(joint_errors(pred, gt).mean())


def invert_norm(xy: np.ndarray, seq: str) -> np.ndarray:
    w, h = IMAGE_SIZES[seq]
    return (np.asarray(xy, np.float64) + np.array([1.0, h / w])) * (w / 2.0)


def to_display(xyz: np.ndarray) -> np.ndarray:
    xyz = np.asarray(xyz, np.float64)
    return np.stack([xyz[..., 0], xyz[..., 2], -xyz[..., 1]], axis=-1)


def project(xyz: np.ndarray) -> np.ndarray:
    P = to_display(xyz)
    a, e = np.deg2rad(AZ), np.deg2rad(EL)
    X, Z, UP = P[..., 0], P[..., 1], P[..., 2]
    u = X * np.cos(a) + Z * np.sin(a)
    depth = -X * np.sin(a) + Z * np.cos(a)
    v = UP * np.cos(e) - depth * np.sin(e)
    return np.stack([u, v], axis=-1)


def skeleton_color(c: int, p: int) -> str:
    if c in LEFT_IDS or p in LEFT_IDS:
        return COL_L
    if c in RIGHT_IDS or p in RIGHT_IDS:
        return COL_R
    return COL_T


# ------------------------------------------------------------------ 数据装载
def load_dumps() -> dict:
    out = {}
    for mid, run, _label, _tier in MODELS:
        p = DUMPS / f"{run}_vnext2_fp32.npz"
        d = np.load(p, allow_pickle=True)
        idx = {(str(s), int(st)): i for i, (s, st) in enumerate(zip(d["seq"], d["start"]))}
        out[mid] = {"path": p, "sha256": sha(p), "run": run, "npz": d, "idx": idx}
    return out


def load_official(seq: str) -> dict:
    import h5py  # noqa: PLC0415

    p = RGB_ROOT / seq / "annot_data.mat"
    with h5py.File(p, "r") as f:
        a2 = np.asarray(f["annot2"])            # (N,1,17,2) 官方序、px
        univ = np.asarray(f["univ_annot3"])     # (N,1,17,3) 官方序、mm
        valid = np.asarray(f["valid_frame"]).ravel()
        bb_shape = getattr(f[f["bb_crop"][0, 0]], "shape", None)
    return {"path": p, "sha256": sha(p), "annot2": a2, "univ": univ,
            "valid_frame": valid, "bb_crop_shape": list(bb_shape) if bb_shape else None}


def load_model_input(seq: str) -> np.ndarray:
    from src.data.three_dhp import load_3dhp  # noqa: PLC0415

    _p3, p2, _v = load_3dhp(ROOT / "data/3dhp", train=False)
    return np.asarray(p2[seq], np.float64)[:, :, :2]


def rgb_row(seq: str, frame: int) -> dict:
    for r in csv.DictReader(RGB_MAP.open(encoding="utf-8")):
        if r["sequence_id"] == seq and int(r["original_frame_id"]) == frame:
            return r
    raise SystemExit(f"[FATAL] RGB_FRAME_MAP 缺 {seq}:{frame}")


# ------------------------------------------------------------------ 单例提取
def extract(case: dict, dumps: dict, off: dict, gt2d_norm: np.ndarray) -> dict:
    seq, frame = case["seq"], case["frame"]
    win_start = (frame // CHUNK) * CHUNK
    pos = frame - win_start
    rec: dict = {"case": case, "win_start": win_start, "pos": pos}

    # --- 官方标注与 RGB 身份
    row = rgb_row(seq, frame)
    rec["rgb_map_row"] = row
    rec["annot_row"] = int(row["official_annot_row"])
    # 图像实测：尺寸（只读头）+ 哈希，与 RGB_FRAME_MAP 记录逐项对账
    ip = ROOT / "data/raw/3dhp_official" / row["image_rel_path"]
    if ip.exists():
        from PIL import Image  # noqa: PLC0415

        with Image.open(ip) as im:
            rec["rgb_actual_size"] = list(im.size)
        rec["rgb_actual_sha"] = sha(ip)
        rec["rgb_sha_match"] = bool(row["image_sha256"]) and rec["rgb_actual_sha"] == row["image_sha256"]
        rec["rgb_size_match"] = (rec["rgb_actual_size"] ==
                                 [int(row["image_width"]), int(row["image_height"])])
    else:
        rec["rgb_actual_size"] = None
        rec["rgb_actual_sha"] = None
        rec["rgb_sha_match"] = False
        rec["rgb_size_match"] = False
    a2 = off["annot2"][frame, 0]                       # (17,2) 官方序 px
    a2_proto = to_protocol(a2)                          # (17,2/3) 协议序
    rec["annot2_official"] = a2
    rec["annot2_protocol"] = a2_proto[:, :2]
    univ = off["univ"][frame, 0]
    rec["univ_official"] = univ
    univ_proto = to_protocol(univ)
    rec["univ_protocol"] = univ_proto
    rec["valid_frame_flag"] = float(off["valid_frame"][frame])

    # --- 模型输入 2D 与逆归一化核验
    norm = gt2d_norm[frame]
    pix = invert_norm(norm, seq)
    rec["gt2d_norm"] = norm
    rec["gt2d_pix"] = pix
    rec["annot2_diff_max"] = float(np.abs(pix - rec["annot2_protocol"]).max())

    # --- 各模型该帧
    preds, meta = {}, {}
    for mid, *_ in MODELS:
        di = dumps[mid]
        i = di["idx"][(seq, win_start)]
        nz = di["npz"]
        preds[mid] = nz["pred"][i, pos].astype(np.float64)
        gt = nz["target"][i, pos].astype(np.float64)
        meta[mid] = {"eval_mask": bool(nz["eval_mask"][i, pos]),
                     "ann_valid": bool(nz["ann_valid"][i, pos]),
                     "is_original": bool(nz["is_original"][i, pos])}
    rec["preds"] = preds
    rec["masks"] = meta
    rec["gt_rootrel"] = gt
    rec["gt_abs_protocol_from_dump"] = None

    # GT 身份：dump target 必须等于 (官方 univ 协议序 − 骨盆)
    rec["target_vs_univ_max"] = float(np.abs(root_align(univ_proto) - gt).max())

    # --- 误差
    rec["errors"] = {m: joint_errors(p, gt) for m, p in preds.items()}
    rec["mpjpe"] = {m: float(rec["errors"][m].mean()) for m in preds}

    # --- 裁剪框（以协议序 GT 2D 包围盒 + 固定 padding，确定性可复算）
    xy = rec["annot2_protocol"]
    w, h = IMAGE_SIZES[seq]
    lo, hi = xy.min(0), xy.max(0)
    pad = CROP_PAD * float(max(hi - lo))
    x0, y0 = float(max(lo[0] - pad, 0.0)), float(max(lo[1] - pad, 0.0))
    x1, y1 = float(min(hi[0] + pad, w - 1)), float(min(hi[1] + pad, h - 1))
    rec["crop"] = {"x0": float(x0), "y0": float(y0), "x1": float(x1), "y1": float(y1),
                   "w": float(x1 - x0), "h": float(y1 - y0), "pad_ratio": CROP_PAD,
                   "pad_px": float(pad), "img_w": w, "img_h": h}
    return rec


# ------------------------------------------------------------------ 写盘
def write_case(rec: dict, dumps: dict) -> list[dict]:
    d = PKG / rec["case"]["dir"]
    d.mkdir(parents=True, exist_ok=True)
    ld = LOCAL / rec["case"]["dir"]
    ld.mkdir(parents=True, exist_ok=True)
    seq, frame = rec["case"]["seq"], rec["case"]["frame"]
    files = []

    def wr(name: str, text: str) -> None:
        p = d / name
        p.write_text(text, encoding="utf-8")
        files.append({"path": f"{rec['case']['dir']}/{name}", "bytes": p.stat().st_size})

    def wrcsv(name: str, header: list[str], rows: list[list]) -> None:
        p = d / name
        with p.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(rows)
        files.append({"path": f"{rec['case']['dir']}/{name}", "bytes": p.stat().st_size})

    # --- RGB 指针（不复制像素）
    row = rec["rgb_map_row"]
    rgb_abs = ROOT / "data/raw/3dhp_official" / row["image_rel_path"]
    rgb_info = {"official_rel_path": row["image_rel_path"],
                "official_file_name": Path(row["image_rel_path"]).name,
                "absolute_path_on_workstation": str(rgb_abs),
                "exists": rgb_abs.exists(),
                "sha256": row["image_sha256"] or None,
                "width": int(row["image_width"] or 0), "height": int(row["image_height"] or 0),
                "note": "像素受 MPI-INF-3DHP license 限制，未随包外发；见 LICENSE_SCOPE.md"}
    wr("RGB_LOCAL_POINTER.json", json.dumps(rgb_info, ensure_ascii=False, indent=2))

    # --- 裁剪参数
    wr("CROP_PARAMS.json", json.dumps(
        {"crop_box_px": {k: round(v, 3) for k, v in rec["crop"].items()
                         if k in ("x0", "y0", "x1", "y1", "w", "h")},
         "pad_ratio": rec["crop"]["pad_ratio"], "pad_px": round(rec["crop"]["pad_px"], 3),
         "source_image_size": [rec["crop"]["img_w"], rec["crop"]["img_h"]],
         "transform": {"type": "integer_bbox_crop", "scale": 1.0,
                       "origin_in_source_px": [int(rec["crop"]["x0"]), int(rec["crop"]["y0"])],
                       "formula": "px_in_crop = px_in_source - (x0, y0); 无 resize、无旋转、无插值"},
         "derived_from": "协议序 GT 2D 包围盒（官方 annot2 经关节序置换），确定性可复算"}, indent=2))

    # --- 2D 关节（官方序 / 协议序 / 模型输入）
    rows = []
    for j, nm in enumerate(OFFICIAL_NAMES):
        rows.append([j, nm, f"{rec['annot2_official'][j, 0]:.4f}",
                     f"{rec['annot2_official'][j, 1]:.4f}",
                     NATIVE_TO_PROTO.get(j, ""),
                     PROTO_NAMES[NATIVE_TO_PROTO[j]] if j in NATIVE_TO_PROTO else ""])
    wrcsv("joints2d_official_px.csv",
          ["official_index", "official_name", "x_px", "y_px", "protocol_index", "protocol_name"],
          rows)

    rows = [[j, PROTO_NAMES[j], f"{rec['annot2_protocol'][j, 0]:.4f}",
             f"{rec['annot2_protocol'][j, 1]:.4f}",
             f"{rec['gt2d_pix'][j, 0]:.4f}", f"{rec['gt2d_pix'][j, 1]:.4f}",
             f"{rec['gt2d_norm'][j, 0]:.8f}", f"{rec['gt2d_norm'][j, 1]:.8f}"]
            for j in range(17)]
    wrcsv("joints2d_protocol.csv",
          ["protocol_index", "joint_name", "official_annot2_x_px", "official_annot2_y_px",
           "model_input_inverted_x_px", "model_input_inverted_y_px",
           "model_input_x_norm", "model_input_y_norm"], rows)
    wr("joints2d_notes.txt",
       "official_annot2_* 来自官方 annot_data.mat 经关节序置换；\n"
       "model_input_* 为模型实际吃到的归一化坐标（x/w*2-1, y/w*2-h/w）及其逆变换；\n"
       f"两者逐点最大差 = {rec['annot2_diff_max']:.3e} px（应≈0，用于证明 2D 输入无误）。\n"
       f"归一化声明尺寸（无 RGB 实测时为声明值）：{rec['crop']['img_w']}×{rec['crop']['img_h']}\n")

    # --- 3D GT（绝对 + 根相对）
    rows = [[j, OFFICIAL_NAMES[j], *[f"{rec['univ_official'][j, k]:.4f}" for k in range(3)]]
            for j in range(17)]
    wrcsv("gt3d_absolute_official_order_mm.csv",
          ["official_index", "official_name", "x_mm", "y_mm", "z_mm"], rows)
    rows = [[j, PROTO_NAMES[j], *[f"{rec['univ_protocol'][j, k]:.4f}" for k in range(3)],
             *[f"{rec['gt_rootrel'][j, k]:.4f}" for k in range(3)]] for j in range(17)]
    wrcsv("gt3d_protocol_mm.csv",
          ["protocol_index", "joint_name", "x_abs_mm", "y_abs_mm", "z_abs_mm",
           "x_rootrel_mm", "y_rootrel_mm", "z_rootrel_mm"], rows)

    # --- 六模型预测（根相对）+ 三主模型的绝对坐标
    for mid, _run, label, _tier in MODELS:
        P = rec["preds"][mid]
        rows = [[j, PROTO_NAMES[j], *[f"{P[j, k]:.4f}" for k in range(3)]] for j in range(17)]
        wrcsv(f"pred_{mid}.csv", ["protocol_index", "joint_name", "x_mm", "y_mm", "z_mm"], rows)
    pelvis_abs = rec["univ_protocol"][ROOT_ID]
    for mid in ("nobias", "mixste_matched", "gmcaformer_full"):
        P = rec["preds"][mid] + pelvis_abs          # 仅平移，不改形状/姿态
        rows = [[j, PROTO_NAMES[j], *[f"{P[j, k]:.4f}" for k in range(3)]] for j in range(17)]
        wrcsv(f"pred_{mid}_absolute_mm.csv",
              ["protocol_index", "joint_name", "x_mm", "y_mm", "z_mm"], rows)

    # --- 逐关节误差
    rows = []
    for mid, _run, label, _tier in MODELS:
        e = rec["errors"][mid]
        dx = root_align(rec["preds"][mid]) - root_align(rec["gt_rootrel"])
        for j in range(17):
            rows.append([mid, label, j, PROTO_NAMES[j],
                         f"{dx[j, 0]:+.4f}", f"{dx[j, 1]:+.4f}", f"{dx[j, 2]:+.4f}",
                         f"{e[j]:.4f}"])
    wrcsv("errors_per_joint.csv",
          ["model_id", "model_label", "protocol_index", "joint_name",
           "dx_mm", "dy_mm", "dz_mm", "euclid_err_mm"], rows)

    # --- 帧级指标
    rows = []
    for mid, _run, label, _tier in MODELS:
        e = rec["errors"][mid]
        rows.append([mid, label, f"{rec['mpjpe'][mid]:.4f}", f"{e.min():.4f}",
                     f"{e.max():.4f}", int(np.argmax(e)), PROTO_NAMES[int(np.argmax(e))],
                     rec["masks"][mid]["eval_mask"], rec["masks"][mid]["ann_valid"]])
    wrcsv("frame_metrics.csv",
          ["model_id", "model_label", "mpjpe_mm", "joint_err_min_mm", "joint_err_max_mm",
           "worst_joint_index", "worst_joint_name", "eval_mask", "ann_valid"], rows)

    # --- NPZ（全部数值）
    npz = {
        "joint_names": np.array(PROTO_NAMES),
        "official_joint_names": np.array(OFFICIAL_NAMES),
        "parents": np.array(PARENTS),
        "gt3d_absolute_official_order_mm": rec["univ_official"],
        "gt3d_absolute_protocol_mm": rec["univ_protocol"],
        "gt3d_rootrel_mm": rec["gt_rootrel"],
        "joints2d_official_px": rec["annot2_official"],
        "joints2d_protocol_px": rec["annot2_protocol"],
        "joints2d_model_input_norm": rec["gt2d_norm"],
        "joints2d_model_input_inverted_px": rec["gt2d_pix"],
        "crop_box_px": np.array([rec["crop"][k] for k in ("x0", "y0", "x1", "y1")]),
        "pelvis_absolute_mm": pelvis_abs,
    }
    for mid, *_ in MODELS:
        npz[f"pred_{mid}_rootrel_mm"] = rec["preds"][mid]
        npz[f"pred_{mid}_absolute_mm"] = rec["preds"][mid] + pelvis_abs
        npz[f"err_{mid}_mm"] = rec["errors"][mid]
    npz["mpjpe_mm"] = np.array([rec["mpjpe"][m] for m, *_ in MODELS])
    npz["case_meta"] = np.array(json.dumps(
        {"seq": seq, "frame": frame, "window_start": rec["win_start"],
         "pos_in_window": rec["pos"], "role": rec["case"]["role"],
         "models": [m for m, *_ in MODELS], "units": "mm"},
        ensure_ascii=False))
    p = d / "case_data.npz"
    np.savez_compressed(p, **npz)
    files.append({"path": f"{rec['case']['dir']}/case_data.npz", "bytes": p.stat().st_size})

    # --- 本地 RGB 资产（仅本机）
    if rgb_abs.exists():
        from PIL import Image  # noqa: PLC0415

        img = Image.open(rgb_abs).convert("RGB")
        img.save(ld / "rgb_original.jpg", quality=95)
        box = (int(round(rec["crop"]["x0"])), int(round(rec["crop"]["y0"])),
               int(round(rec["crop"]["x1"])), int(round(rec["crop"]["y1"])))
        img.crop(box).save(ld / "rgb_crop.jpg", quality=95)
        rec["rgb_size_px"] = list(img.size)
        rec["crop_size_px"] = [box[2] - box[0], box[3] - box[1]]
    return files


# ------------------------------------------------------------------ 图件
def draw_2d(rec: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = PKG / rec["case"]["dir"]
    xy = rec["annot2_protocol"]
    fig, ax = plt.subplots(figsize=(5.2, 5.2))
    for c, p in enumerate(PARENTS):
        if p < 0:
            continue
        ax.plot([xy[c, 0], xy[p, 0]], [xy[c, 1], xy[p, 1]], color=skeleton_color(c, p),
                lw=2.0, solid_capstyle="round")
    ax.scatter(xy[:, 0], xy[:, 1], s=16, c="white", edgecolors="#111", linewidths=0.7,
               zorder=4)
    for j in range(17):
        ax.annotate(f"{j}:{PROTO_NAMES[j]}", (xy[j, 0], xy[j, 1]),
                    textcoords="offset points", xytext=(4, 3), fontsize=4.6, color="#333")
    lo, hi = xy.min(0), xy.max(0)
    pad = 0.12 * float(max(hi - lo))
    ax.set_xlim(lo[0] - pad, hi[0] + pad)
    ax.set_ylim(hi[1] + pad, lo[1] - pad)      # 图像坐标 y 向下
    ax.set_aspect("equal")
    ax.set_xlabel("x (px, source image)")
    ax.set_ylabel("y (px, downward positive)")
    ax.set_title(f"GT 2D · {rec['case']['seq']}:{rec['case']['frame']} "
                 f"(official annot2 → protocol order)", fontsize=8)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(d / "fig_2d_skeleton.png", dpi=300, facecolor="white")
    plt.close(fig)


def _view(P: np.ndarray) -> tuple[float, float, float]:
    """按投影点云给出 (cx, cy, half)：居中且留 10% 边距，保证各面板同尺度。"""
    Q = np.asarray(P, np.float64).reshape(-1, 2)
    lo, hi = Q.min(0), Q.max(0)
    c = (lo + hi) / 2.0
    half = float(np.max(hi - lo)) * 0.55
    return float(c[0]), float(c[1]), half


def _panel(ax, xyz, title, gt=None, annotate=False, view=None, err=None) -> None:
    # dump 的 pred 带非零根（模型自身坐标系），GT 为骨盆零；显示前统一 root 对齐
    P = project(root_align(xyz))
    if gt is not None:
        G = project(root_align(gt))
        for c, p in enumerate(PARENTS):
            if p < 0:
                continue
            ax.plot([G[c, 0], G[p, 0]], [G[c, 1], G[p, 1]], color="#9a9a9a", lw=1.1,
                    ls=(0, (4, 3)), zorder=1)
    for c, p in enumerate(PARENTS):
        if p < 0:
            continue
        ax.plot([P[c, 0], P[p, 0]], [P[c, 1], P[p, 1]], color=skeleton_color(c, p),
                lw=2.0, solid_capstyle="round", zorder=3)
    ax.scatter(P[:, 0], P[:, 1], s=9, c="white", edgecolors="#222", linewidths=0.6, zorder=4)
    if annotate and err is not None:
        for j in (3, 6, 13, 16):
            ax.annotate(f"{PROTO_NAMES[j]}\n{err[j]:.1f} mm", (P[j, 0], P[j, 1]),
                        textcoords="offset points", xytext=(5, -2), fontsize=4.6)
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(title, fontsize=8)
    if view is not None:
        cx, cy, half = view
        ax.set_xlim(cx - half, cx + half); ax.set_ylim(cy - half, cy + half)


def draw_3d(rec: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = PKG / rec["case"]["dir"]
    gt = rec["gt_rootrel"]
    allp = project(root_align(np.stack([gt] + [rec["preds"][m] for m in
                                          ("nobias", "mixste_matched", "gmcaformer_full")])))
    view = _view(allp)
    core = [("nobias", "No bias"), ("mixste_matched", "MixSTE-Matched"),
            ("gmcaformer_full", "GMCAFormer-Full")]
    fig, axes = plt.subplots(1, 4, figsize=(13.0, 3.8))
    for ax, (mid, label) in zip(axes, core):
        _panel(ax, rec["preds"][mid], f"{label}\nMPJPE {rec['mpjpe'][mid]:.2f} mm",
               gt=gt, annotate=True, view=view, err=rec["errors"][mid])
    _panel(axes[3], gt, "3D GT (root aligned)", view=view)
    fig.suptitle(f"{rec['case']['seq']}:{rec['case']['frame']} · {rec['case']['role']} · "
                 "gray dashed = GT 3D · numbers = true 3D joint error (mm)", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(d / "fig_3d_models.png", dpi=300, facecolor="white")
    plt.close(fig)

    # 备选三模型
    allp2 = project(root_align(np.stack([gt] + [rec["preds"][m] for m in
                                           ("frozen", "shared", "mixste_matched_graph")])))
    view2 = _view(allp2)
    fig, axes = plt.subplots(1, 4, figsize=(13.0, 3.8))
    for ax, (mid, label) in zip(axes, [("frozen", "GMCAFormer-Frozen"),
                                       ("shared", "GMCAFormer-Shared"),
                                       ("mixste_matched_graph", "MixSTE-Matched + Graph")]):
        _panel(ax, rec["preds"][mid], f"{label}\nMPJPE {rec['mpjpe'][mid]:.2f} mm",
               gt=gt, annotate=True, view=view2, err=rec["errors"][mid])
    _panel(axes[3], gt, "3D GT (root aligned)", view=view2)
    fig.suptitle(f"{rec['case']['seq']}:{rec['case']['frame']} · optional models", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(d / "fig_3d_optional_models.png", dpi=300, facecolor="white")
    plt.close(fig)


def draw_errors(rec: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = PKG / rec["case"]["dir"]
    mids = ["nobias", "mixste_matched", "gmcaformer_full", "frozen", "shared",
            "mixste_matched_graph"]
    labels = [dict((m, l) for m, _r, l, _t in MODELS)[m] for m in mids]
    order = np.argsort(-rec["errors"]["nobias"])
    fig, ax = plt.subplots(figsize=(9.0, 4.2))
    wbar = 0.8 / len(mids)
    colors = ["#9aa3ab", "#e08b3c", "#1f6fb4", "#7a4f9e", "#6b8e23", "#c8462f"]
    for k, (mid, label) in enumerate(zip(mids, labels)):
        ax.bar(np.arange(17) + (k - (len(mids) - 1) / 2) * wbar, rec["errors"][mid][order],
               wbar, label=f"{label} ({rec['mpjpe'][mid]:.2f})", color=colors[k])
    ax.set_xticks(range(17))
    ax.set_xticklabels([f"{j}:{PROTO_NAMES[j]}" for j in order], rotation=60, ha="right",
                       fontsize=6)
    ax.set_ylabel("3D error (mm)")
    ax.set_title(f"{rec['case']['seq']}:{rec['case']['frame']} per-joint error "
                 "(legend shows frame MPJPE)", fontsize=9)
    ax.legend(fontsize=6.5, ncol=2, frameon=False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(d / "fig_3d_errors.png", dpi=300, facecolor="white")
    plt.close(fig)


def draw_local_rgb(rec: dict) -> None:
    """仅本机：RGB + GT2D 叠加，以及含 RGB 的五列合成图。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.image import imread

    ld = LOCAL / rec["case"]["dir"]
    if not (ld / "rgb_crop.jpg").exists():
        return
    box = rec["crop"]
    xy = rec["annot2_protocol"]
    img = imread(ld / "rgb_crop.jpg")
    fig, ax = plt.subplots(figsize=(6.0, 6.0 * img.shape[0] / img.shape[1]))
    ax.imshow(img)
    for c, p in enumerate(PARENTS):
        if p < 0:
            continue
        ax.plot([xy[c, 0] - box["x0"], xy[p, 0] - box["x0"]],
                [xy[c, 1] - box["y0"], xy[p, 1] - box["y0"]],
                color=skeleton_color(c, p), lw=1.8, solid_capstyle="round")
    ax.scatter(xy[:, 0] - box["x0"], xy[:, 1] - box["y0"], s=9, c="white",
               edgecolors="#111", linewidths=0.6, zorder=4)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f"RGB + GT 2D · {rec['case']['seq']}:{rec['case']['frame']} (LOCAL_ONLY)",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(ld / "preview_rgb_overlay.png", dpi=250, facecolor="white")
    plt.close(fig)

    gt = rec["gt_rootrel"]
    allp = project(root_align(np.stack([gt] + [rec["preds"][m] for m in
                                          ("nobias", "mixste_matched", "gmcaformer_full")])))
    view = _view(allp)
    fig, axes = plt.subplots(1, 5, figsize=(16.0, 3.8))
    axes[0].imshow(img)
    for c, p in enumerate(PARENTS):
        if p < 0:
            continue
        axes[0].plot([xy[c, 0] - box["x0"], xy[p, 0] - box["x0"]],
                     [xy[c, 1] - box["y0"], xy[p, 1] - box["y0"]],
                     color=skeleton_color(c, p), lw=1.6)
    axes[0].set_xticks([]); axes[0].set_yticks([])
    axes[0].set_title("RGB + GT 2D (LOCAL_ONLY)", fontsize=8)
    for ax, (mid, label) in zip(axes[1:4], [("nobias", "No bias"),
                                            ("mixste_matched", "MixSTE-Matched"),
                                            ("gmcaformer_full", "GMCAformer-Full")]):
        _panel(ax, rec["preds"][mid], f"{label}\nMPJPE {rec['mpjpe'][mid]:.2f} mm",
               gt=gt, annotate=True, view=view, err=rec["errors"][mid])
    _panel(axes[4], gt, "3D GT (root aligned)", view=view)
    fig.suptitle(f"{rec['case']['seq']}:{rec['case']['frame']} composite preview "
                 "(LOCAL_ONLY, with real pixels)", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(ld / "preview_composite.png", dpi=250, facecolor="white")
    plt.close(fig)


# ------------------------------------------------------------------ 全局表
def write_global(recs: list[dict], dumps: dict, off: dict) -> list[dict]:
    files = []

    def csvw(name, header, rows):
        p = PKG / name
        with p.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(rows)
        files.append({"path": name, "bytes": p.stat().st_size})

    # JOINT_MAPPING
    rows = []
    for j, nm in enumerate(PROTO_NAMES):
        off_idx = next((k for k, v in NATIVE_TO_PROTO.items() if v == j), "")
        rows.append([j, nm, off_idx, OFFICIAL_NAMES[off_idx] if off_idx != "" else
                     "(derived: shoulders midpoint)", PARENTS[j],
                     PROTO_NAMES[PARENTS[j]] if PARENTS[j] >= 0 else "",
                     "L" if j in LEFT_IDS else ("R" if j in RIGHT_IDS else "C"),
                     "derived" if j == 8 else ("native" if off_idx != "" else "derived")])
    csvw("JOINT_MAPPING.csv",
         ["protocol_index", "protocol_name", "official_index", "official_name", "parent_index",
          "parent_name", "side", "provenance"], rows)

    csvw("SKELETON_EDGES.csv", ["parent_index", "parent_name", "child_index", "child_name",
                                "side", "color_hex"],
         [[p, PROTO_NAMES[p], c, PROTO_NAMES[c],
           "L" if c in LEFT_IDS else ("R" if c in RIGHT_IDS else "C"), skeleton_color(c, p)]
          for c, p in enumerate(PARENTS) if p >= 0])

    # FRAME_IDENTITY
    rows = []
    for r in recs:
        c = r["case"]
        row = r["rgb_map_row"]
        rows.append([c["seq"], c["frame"], r["annot_row"], row.get("official_frame_field", ""),
                     Path(row["image_rel_path"]).name, row["image_exists"],
                     row["image_width"], row["image_height"], row["image_sha256"],
                     row["annotation_valid"], r["win_start"], r["pos"],
                     r["win_start"] // CHUNK, int(r["masks"]["nobias"]["eval_mask"]),
                     int(r["masks"]["nobias"]["ann_valid"]),
                     f"{r['annot2_diff_max']:.3e}", f"{r['target_vs_univ_max']:.3e}",
                     f"{r['valid_frame_flag']:.0f}",
                     r.get("rgb_actual_size", ["", ""])[0] if r.get("rgb_actual_size") else "",
                     r.get("rgb_actual_size", ["", ""])[1] if r.get("rgb_actual_size") else "",
                     r.get("rgb_actual_sha") or "",
                     ("n/a" if not (row["image_sha256"] or "") else
                      int(r["rgb_actual_sha"] == row["image_sha256"])),
                     int(bool(r.get("rgb_size_match")))])
    csvw("FRAME_IDENTITY.csv",
         ["sequence_id", "original_frame_id_0based", "official_annot_row_0based",
          "official_frame_field_1based", "official_image_file", "image_exists",
          "image_width", "image_height", "image_sha256", "official_annotation_valid",
          "window_start", "pos_in_window", "window_index", "eval_mask", "ann_valid",
          "annot2_vs_model_input_max_px", "target_vs_official_univ_max_mm",
          "official_valid_frame_flag", "image_width_actual", "image_height_actual",
          "image_sha256_actual", "sha_matches_map", "size_matches_map"], rows)

    # METRIC_VERIFICATION
    rows = []
    for r in recs:
        for mid in ("nobias", "mixste_matched", "gmcaformer_full", "frozen", "shared",
                    "mixste_matched_graph"):
            lab = dict((m, l) for m, _r, l, _t in MODELS)[mid]
            got = r["mpjpe"][mid]
            exp = r["case"]["expect"].get(mid)
            if exp is None:
                rows.append([r["case"]["dir"], mid, lab, f"{got:.4f}", "", "", "n/a",
                             "recomputed only (no external reference)"])
            else:
                rows.append([r["case"]["dir"], mid, lab, f"{got:.4f}", f"{exp:.2f}",
                             f"{got - exp:+.4f}", "PASS" if abs(got - exp) <= 0.005 else "FAIL",
                             "ref = 审阅值（两位小数），容差 ±0.005 mm"])
    csvw("METRIC_VERIFICATION.csv",
         ["case_dir", "model_id", "model_label", "mpjpe_recomputed_mm", "mpjpe_reference_mm",
          "diff_mm", "verdict", "note"], rows)
    return files


def write_docs(recs: list[dict], dumps: dict, off: dict) -> list[dict]:
    files = []
    lic = LICENSE_TXT.read_text(encoding="utf-8", errors="replace")
    (PKG / "LICENSE_SCOPE.md").write_text(f"""# 数据集许可核查与交付范围

## 1. 依据（原文摘录，`data/raw/_official_tool/mpi_inf_3dhp/license.txt`）

> Permission is hereby granted ... to use the Software for any **non-commercial** purpose.
> ... **Publication, redistribution and (re)selling** of the software, of modifications,
> extensions, and derivatives of it, and of other software containing portions of the
> licensed Software, are **not permitted**.

引用要求（使用即须在文档/论文中引用）：
1. VNect (ACM TOG, SIGGRAPH'17) — Mehta et al.
2. Monocular 3D Human Pose Estimation In The Wild (3DV 2017) — Mehta et al.

文件 SHA-256：`{sha(LICENSE_TXT)}`

## 2. 结论（对本任务）

| 用途 | 判定 | 处理 |
|---|---|---|
| 论文中发表由本数据得到的**统计结果、坐标、曲线、无像素骨架图** | 允许（学术非商业，须引用两篇文献） | 随包外发 |
| 将**真实 RGB 像素**（原图/裁剪图/含像素合成图）传输给外部绘图服务（ChatGPT 等）或再分发 | **不允许** | **不随包外发** |
| 在工作站本地使用像素进行绘稿、核验 | 允许 | 保留在 `_LOCAL_ONLY_RGB/` |

因此本包只含：坐标（NPZ/CSV）、裁剪参数、骨架拓扑、无像素初稿、可复跑脚本。
**像素**留在工作站 `_LOCAL_ONLY_RGB/`，其路径与 SHA-256 记录在每例
`RGB_LOCAL_POINTER.json` 与 `FRAME_IDENTITY.csv`，便于 ChatGPT 设计版式后
由工作站本地脚本一次性合成（`scripts/` 内 `--with-rgb` 路径）。

## 3. 特别说明

* 本包内 `fig_*.png` 全部由 matplotlib 从**坐标**渲染，不含任何照片像素；
* 若论文需要放真实照片，请按上表在**本机**生成，并在图注中引用上述两篇文献；
* 未对 `bb_crop` 字段做语义假设（官方 mat 中该字段为 (34,1)，语义未在文档中给出，
  经检验**不是**常量偏移，故未用于裁剪）。
""", encoding="utf-8")
    files.append({"path": "LICENSE_SCOPE.md", "bytes": (PKG / "LICENSE_SCOPE.md").stat().st_size})

    (PKG / "COORDINATE_SYSTEM.md").write_text("""# 坐标系统、单位与对齐方式

## 1. 3D

| 项 | 定义 |
|---|---|
| 单位 | **毫米 (mm)** |
| 轴 | 3DHP 原始相机坐标：`x` 横向（右为正）、`y` **向下为正**（头 y≈−554，踝 y≈+800）、`z` 景深（离散度最小） |
| 关节序 | 17 关节协议序（`JOINT_MAPPING.csv`）：0 pelvis, 1 hip_R … 10 head, 11 sho_L … 16 wri_R |
| 根对齐 | **骨盆根相对**：所有 `*_rootrel_mm` 已减去 pelvis（索引 0），pelvis 恒为 (0,0,0) |
| 绝对坐标 | `gt3d_absolute_protocol_mm` = 官方 `univ_annot3`（协议序，未减根）；`pred_*_absolute_mm` = 根相对预测 + **GT** 骨盆绝对位置（仅平移，不改姿态） |
| 评测口径 | MPJPE = 17 关节 root 对齐后欧氏距离均值；**不做** Procrustes/尺度/旋转拟合 |
| 数值身份 | dump `target` 与 (官方 univ_annot3 协议序 − 骨盆) 的最大绝对差见 `FRAME_IDENTITY.csv` 的 `target_vs_official_univ_max_mm` |

## 2. 2D

| 项 | 定义 |
|---|---|
| 官方标注 | `annot_data.mat` → `annot2`，**像素**，官方 17 序（0 head_top … 14 pelvis, 15 spine, 16 head） |
| 协议序像素 | 官方序经 `THREE_DHP_NATIVE_TO_PROTOCOL` 置换；`thorax` 由双肩中点构造 |
| 模型输入 | 归一化：`x_n = x/w*2 − 1`，`y_n = y/w*2 − h/w`，w×h = 2048×2048（TS1–TS4）；TS5/TS6 为 1920×1080 |
| 逆变换 | `x = (x_n + 1)·w/2`，`y = (y_n + h/w)·w/2`；与原图坐标**逐点一致**（见 `annot2_vs_model_input_max_px`，量级 1e-13） |
| 裁剪 | 整数包围盒 `(x0, y0, x1, y1)`，`px_in_crop = px_in_source − (x0, y0)`，**无 resize / 无旋转 / 无插值** |

## 3. 固定绘制视角（初步图件用，非论文最终版式）

* 3D→显示：`display = (x, z, −y)`，第三分量为竖直向上；
* 正交投影：方位角 28°、俯仰角 12°；
* 每行共用同一 `half` 尺度（跨模型与 GT 取最大绝对值），保证不同面板尺度一致。
""", encoding="utf-8")
    files.append({"path": "COORDINATE_SYSTEM.md",
                  "bytes": (PKG / "COORDINATE_SYSTEM.md").stat().st_size})

    prov = {
        "generated": "2026-12-11",
        "task": "Fig.9 raw asset extraction (no training, no GPU inference)",
        "workspace": str(ROOT),
        "cases": [{"dir": r["case"]["dir"], "seq": r["case"]["seq"],
                   "frame_0based": r["case"]["frame"], "role": r["case"]["role"],
                   "window_start": r["win_start"], "pos_in_window": r["pos"],
                   "official_image": r["rgb_map_row"]["image_rel_path"],
                   "rgb_exists": bool(int(r["rgb_map_row"]["image_exists"] or 0)),
                   "rgb_sha256": r.get("rgb_actual_sha") or None,
                   "rgb_sha_source": ("measured_this_run"
                                      if not (r["rgb_map_row"]["image_sha256"] or "")
                                      else "RGB_FRAME_MAP"),
                   "rgb_size_px_measured": r.get("rgb_actual_size")} for r in recs],
        "dumps": {m: {"run": d["run"], "path": str(d["path"].relative_to(ROOT)),
                      "sha256": d["sha256"], "protocol": "vnext2 FP32 + flip TTA",
                      "arrays": ["pred", "target", "eval_mask", "ann_valid", "seq", "start"]}
                  for m, d in dumps.items()},
        "official_mat": {"path": str(off["path"].relative_to(ROOT)),
                         "sha256": off["sha256"],
                         "fields_used": ["annot2", "univ_annot3", "valid_frame"],
                         "bb_crop_shape": off["bb_crop_shape"],
                         "bb_crop_note": "语义未在官方文档给出，经检验非常量偏移，未使用"},
        "rgb_map": {"path": str(RGB_MAP.relative_to(ROOT)), "sha256": sha(RGB_MAP)},
        "license": {"path": str(LICENSE_TXT.relative_to(ROOT)), "sha256": sha(LICENSE_TXT),
                    "conclusion": "non-commercial use only; redistribution/publication of "
                                  "dataset and derivatives not permitted → RGB not shipped"},
        "protocol": {"chunk": CHUNK, "root_joint": ROOT_ID, "units": "mm",
                     "image_sizes": IMAGE_SIZES,
                     "joint_names": PROTO_NAMES, "parents": list(PARENTS),
                     "crop_pad_ratio": CROP_PAD, "view": {"azimuth_deg": AZ, "elevation_deg": EL}},
        "scripts": {n: {"sha256": sha(SCRIPTS / n), "source": f"experiments/final_viz_v2/scripts/{n}"}
                    for n in ("final_s03_fig09.py", "viz_common.py")},
    }
    (PKG / "PROVENANCE.json").write_text(json.dumps(prov, ensure_ascii=False, indent=2),
                                         encoding="utf-8")
    files.append({"path": "PROVENANCE.json", "bytes": (PKG / "PROVENANCE.json").stat().st_size})

    # METRIC 汇总
    fail = [(r["case"]["dir"], m, r["mpjpe"][m], r["case"]["expect"][m])
            for r in recs for m in r["case"]["expect"]
            if abs(r["mpjpe"][m] - r["case"]["expect"][m]) > 0.005]
    (PKG / "README.md").write_text(f"""# GMCAFormer Fig. 9 原始资产（`GMCAFormer_Fig09_Raw_Assets_FINAL`）

三例 × 六模型的坐标、裁剪参数、骨架拓扑、核验指标与**无像素**初稿。
真实 RGB 像素**不在本包内**（`LICENSE_SCOPE.md`），留在工作站 `_LOCAL_ONLY_RGB/`。

## 目录

```
TS1_Frame0000/  TS1_Frame2420/  TS1_Frame3600/
    case_data.npz                     全部数值（GT/2D/裁剪/6 模型预测/误差/MPJPE）
    RGB_LOCAL_POINTER.json            原图路径 + SHA-256（无像素）
    CROP_PARAMS.json                  裁剪框与坐标变换
    joints2d_official_px.csv          官方 17 关节像素坐标（官方序）
    joints2d_protocol.csv             协议序像素 + 模型归一化输入 + 逆变换
    gt3d_absolute_official_order_mm.csv / gt3d_protocol_mm.csv
    pred_<model>.csv                  6 个模型的根相对预测（mm）
    pred_<model>_absolute_mm.csv      3 个主模型的绝对坐标（+GT 骨盆）
    errors_per_joint.csv              逐关节 dx/dy/dz + 欧氏误差
    frame_metrics.csv                 帧级 MPJPE / 最差关节 / mask
    fig_2d_skeleton.png               GT 2D 骨架（无像素）
    fig_3d_models.png                 三主模型 vs GT（带关节误差数值）
    fig_3d_optional_models.png        Frozen / Shared / MixSTE+Graph vs GT
    fig_3d_errors.png                 六模型逐关节误差柱状图
JOINT_MAPPING.csv  SKELETON_EDGES.csv  FRAME_IDENTITY.csv  METRIC_VERIFICATION.csv
PROVENANCE.json  LICENSE_SCOPE.md  COORDINATE_SYSTEM.md  MANIFEST_SHA256.txt
scripts/                                  提取 + 初步绘图源码
```

## 数值一致性

参考值（mm）与本次复算：`METRIC_VERIFICATION.csv`。
**未通过项：{len(fail)}** {"" if not fail else "→ " + json.dumps(fail, ensure_ascii=False)}

口径：root 对齐（骨盆平移）后的 17 关节欧氏误差均值，FP32 + flip TTA 正式 dump，
不做任何 Procrustes/尺度修正；容差 ±0.005 mm（参考值仅两位小数）。

## 复跑

```bash
python scripts/extract_fig9_assets.py            # 重新生成坐标/核验/无像素图
python scripts/extract_fig9_assets.py --with-rgb # 需本机 RGB，额外产出 LOCAL_ONLY 图
```

## 硬边界

0 次训练、0 次 GPU 推理、未改数值、未重筛案例。
""", encoding="utf-8")
    files.append({"path": "README.md", "bytes": (PKG / "README.md").stat().st_size})
    return files


def main() -> int:
    PKG.mkdir(parents=True, exist_ok=True)
    LOCAL.mkdir(parents=True, exist_ok=True)
    dumps = load_dumps()
    off = load_official("TS1")
    gt2d = load_model_input("TS1")

    recs, all_files = [], []
    for case in CASES:
        rec = extract(case, dumps, off, gt2d)
        recs.append(rec)
        all_files += write_case(rec, dumps)
        draw_2d(rec)
        draw_3d(rec)
        draw_errors(rec)
        for n in ("fig_2d_skeleton.png", "fig_3d_models.png", "fig_3d_optional_models.png",
                  "fig_3d_errors.png"):
            all_files.append({"path": f"{case['dir']}/{n}",
                              "bytes": (PKG / case["dir"] / n).stat().st_size})
        if "--with-rgb" in sys.argv:
            draw_local_rgb(rec)

    all_files += write_global(recs, dumps, off)
    all_files += write_docs(recs, dumps, off)

    # scripts
    scripts = PKG / "scripts"
    scripts.mkdir(exist_ok=True)
    for src, name in ((Path(__file__), "extract_fig9_assets.py"),
                      (SCRIPTS / "final_s03_fig09.py", "reference_fig09_render.py"),
                      (SCRIPTS / "viz_common.py", "viz_common.py")):
        (scripts / name).write_bytes(src.read_bytes())
        all_files.append({"path": f"scripts/{name}", "bytes": (scripts / name).stat().st_size})

    # manifest
    rows = []
    for p in sorted(PKG.rglob("*")):
        if not p.is_file() or p.name == "MANIFEST_SHA256.txt":
            continue
        rows.append(f"{p.relative_to(PKG)}  {sha(p)}  {p.stat().st_size}")
    (PKG / "MANIFEST_SHA256.txt").write_text(
        "# path  sha256  bytes\n" + "\n".join(rows) + "\n", encoding="utf-8")

    # ---- 打包（--pack）
    packs = {}
    if "--pack" in sys.argv:
        import zipfile

        zp = ROOT / "GMCAFormer_Fig09_Raw_Assets_FINAL.zip"
        with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
            for p2 in sorted(PKG.rglob("*")):
                if p2.is_file():
                    z.write(p2, f"{PKG.name}/{p2.relative_to(PKG)}")
        # 回读校验
        man = {}
        for line in (PKG / "MANIFEST_SHA256.txt").read_text().splitlines():
            if not line.strip() or line.startswith("#"):
                continue
            rel, h, _b = line.split()
            man[rel] = h
        bad, miss = [], []
        with zipfile.ZipFile(zp) as z:
            names = set(z.namelist())
            for rel, h in man.items():
                full = f"{PKG.name}/{rel}"
                if full not in names:
                    miss.append(rel)
                elif hashlib.sha256(z.read(full)).hexdigest() != h:
                    bad.append(rel)
        packs["raw_assets"] = {"path": str(zp.relative_to(ROOT)), "sha256": sha(zp),
                               "bytes": zp.stat().st_size, "members": len(names),
                               "manifest_rows": len(man), "missing": miss, "mismatch": bad}

        (LOCAL / "README_LOCAL_ONLY.md").write_text(
            "# LOCAL_ONLY：Fig. 9 真实 RGB 像素\n\n"
            "本目录含 MPI-INF-3DHP 官方测试集真实照片（原图/裁剪图）与含像素初稿。\n"
            "`license.txt` 明确禁止再分发数据集及其派生件，因此：\n\n"
            "1. **不要**上传到任何公网仓库、云盘或外部绘图服务；\n"
            "2. 论文图件如需真实照片，请在本机用 `scripts/extract_fig9_assets.py --with-rgb` 生成；\n"
            "3. 论文正文需引用 VNect(SIGGRAPH'17) 与 3DV'17 两篇文献。\n\n"
            "外发包 `GMCAFormer_Fig09_Raw_Assets_FINAL.zip` 内只有无像素骨架图与坐标。\n",
            encoding="utf-8")

        # 本地包（含真实像素，禁止外发）
        lp = ROOT / "GMCAFormer_Fig09_RGB_LOCAL_ONLY.zip"
        with zipfile.ZipFile(lp, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
            z.write(PKG / "LICENSE_SCOPE.md", f"{LOCAL.name}/LICENSE_SCOPE.md")
            for p2 in sorted(LOCAL.rglob("*")):
                if p2.is_file():
                    z.write(p2, f"{LOCAL.name}/{p2.relative_to(LOCAL)}")
        packs["local_rgb"] = {"path": str(lp.relative_to(ROOT)), "sha256": sha(lp),
                              "bytes": lp.stat().st_size}

    summary = {
        "cases": len(recs), "files": len(rows), "dir": str(PKG.relative_to(ROOT)),
        "packs": packs,
        "mpjpe": {r["case"]["dir"]: {m: round(v, 4) for m, v in r["mpjpe"].items()}
                  for r in recs},
        "checks": {r["case"]["dir"]: {"annot2_max_px": r["annot2_diff_max"],
                                      "target_vs_univ_max_mm": r["target_vs_univ_max"]}
                   for r in recs},
        "local_rgb": str(LOCAL.relative_to(ROOT)),
    }
    (OUT / "EXTRACT_SUMMARY.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                              encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
