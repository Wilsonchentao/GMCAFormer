"""纯 NumPy 公共层：帧-窗口映射、2D 归一化逆变换、误差定义、关节/骨架表。

设计约束
--------
* **不得** import torch / src.*：本文件会被复制进 `GMCAFormer_Visualization_Pilot.zip`，
  在无 GPU、无本工程、无 checkpoint 的机器上运行。
* 所有坐标按 vnext2 协议：17 关节（含根）、毫米、骨盆根相对、T=81 非重叠窗口。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------- 基本常量
TEST_SEQUENCES = ["TS1", "TS2", "TS3", "TS4", "TS5", "TS6"]

#: 2D 标注归一化时使用的图像尺寸（与 src/data/three_dhp.py 完全一致）。
#: 注意：这是数据标注侧的声明尺寸，本地无 RGB 原件，**未经图像实测核对**。
IMAGE_SIZES = {s: ((1920, 1080) if s in ("TS5", "TS6") else (2048, 2048))
               for s in TEST_SEQUENCES}

CHUNK = 81          # 窗口长度（训练/评测协议 T=81）
ROOT_ID = 0         # 骨盆

JOINT_NAMES = ["pelvis", "hip_R", "knee_R", "ankle_R", "hip_L", "knee_L", "ankle_L",
               "spine", "thorax", "neck", "head",
               "sho_L", "elb_L", "wri_L", "sho_R", "elb_R", "wri_R"]

JOINT_DISPLAY = {"pelvis": "pelvis (root)", "hip_R": "right_hip", "knee_R": "right_knee",
                 "ankle_R": "right_ankle", "hip_L": "left_hip", "knee_L": "left_knee",
                 "ankle_L": "left_ankle", "spine": "spine", "thorax": "thorax",
                 "neck": "neck", "head": "head", "sho_L": "left_shoulder",
                 "elb_L": "left_elbow", "wri_L": "left_wrist", "sho_R": "right_shoulder",
                 "elb_R": "right_elbow", "wri_R": "right_wrist"}

LEFT_IDS = [11, 12, 13, 4, 5, 6]
RIGHT_IDS = [14, 15, 16, 1, 2, 3]

#: 17 关节运动链父节点（与 src/models/blocks.py PARENTS_17 一致）
PARENTS = (-1, 0, 1, 2, 0, 4, 5, 0, 7, 8, 9, 8, 11, 12, 8, 14, 15)
EDGES = [(j, p) for j, p in enumerate(PARENTS) if p >= 0]


# ---------------------------------------------------------------- 坐标系
def invert_screen_normalization(xy: np.ndarray, seq: str) -> np.ndarray:
    """把模型输入的归一化 2D 逆变换回**原始图像像素**坐标。

    normalize: xy_n = xy / w * 2 - [1, h/w]  (x、y 都除以 w)
    inverse:   xy   = (xy_n + [1, h/w]) * w / 2
    返回 (...,2) 像素坐标；未做任何 crop / resize（RGB 缺失时无法定义裁剪框）。
    """
    w, h = IMAGE_SIZES[seq]
    xy = np.asarray(xy, dtype=np.float64)
    off = np.array([1.0, h / w], dtype=np.float64)
    return (xy + off) * (w / 2.0)


def forward_screen_normalization(xy_pixel: np.ndarray, seq: str) -> np.ndarray:
    w, h = IMAGE_SIZES[seq]
    return np.asarray(xy_pixel, np.float64) / w * 2 - np.array([1.0, h / w])


# ---------------------------------------------------------------- 帧-窗口映射
def window_of(frame_id: int, chunk: int = CHUNK) -> dict:
    """原始帧号 -> 所属非重叠窗口（vnext2: starts = 0, chunk, 2*chunk, ...）。"""
    start = (int(frame_id) // chunk) * chunk
    return {"window_start": start, "pos_in_window": int(frame_id) - start,
            "window_index": start // chunk}


def frame_records(seq: str, n_frames: int, valid: np.ndarray, chunk: int = CHUNK) -> dict:
    """为一条序列生成逐帧映射表（全部为原始帧，不含 padding 位置）。

    padding 位置（start+t >= n_frames）不属于任何原始帧，故不在本表中；
    它们由 `padding_positions()` 单独给出，便于核对评价器口径。
    """
    n = int(n_frames)
    fid = np.arange(n, dtype=np.int64)
    start = (fid // chunk) * chunk
    valid = np.asarray(valid, dtype=bool).reshape(-1)[:n]
    return {
        "sequence_id": np.array([seq] * n, dtype="<U8"),
        "original_frame_id": fid,
        "window_index": (start // chunk).astype(np.int64),
        "window_start": start,
        "pos_in_window": fid - start,
        "is_original": np.ones(n, dtype=bool),
        "annotation_valid": valid,
        "eval_mask": valid.copy(),          # is_original & annotation_valid
    }


def padding_positions(seq: str, n_frames: int, chunk: int = CHUNK) -> list[dict]:
    """末窗口右端补齐位置（vnext2 的 is_padding，呼应 n_padded_frames 计数）。"""
    n = int(n_frames)
    out = []
    for start in range(0, n, chunk):
        covered = min(start + chunk, n)
        for t in range(covered - start, chunk):
            out.append({"sequence_id": seq, "window_start": start,
                        "pos_in_window": t, "global_index": start + t})
    return out


# ---------------------------------------------------------------- 误差定义
def root_align(x: np.ndarray) -> np.ndarray:
    """骨盆根对齐（vnext2 口径）。输入 (..., J, 3)。"""
    x = np.asarray(x, dtype=np.float64)
    return x - x[..., ROOT_ID:ROOT_ID + 1, :]


def joint_delta(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """pred - gt，单位 mm，形状 (J,3)。**不做**额外 Procrustes/尺度/旋转拟合。"""
    return root_align(pred) - root_align(gt)


def joint_errors_mm(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """逐关节欧氏误差 e(t,j)=||pred-GT||_2 (mm)，形状 (J,)。"""
    return np.linalg.norm(joint_delta(pred, gt), axis=-1)


def frame_mpjpe_mm(pred: np.ndarray, gt: np.ndarray) -> float:
    """MPJPE(t) = mean_j e(t,j)。"""
    return float(np.mean(joint_errors_mm(pred, gt)))


def signed_reduction(err_model: np.ndarray, err_base: np.ndarray) -> np.ndarray:
    """signed 误差改变量 = e_base - e_model；正值=改善，负值=退化（单位 mm）。"""
    return np.asarray(err_base, float) - np.asarray(err_model, float)


# ---------------------------------------------------------------- 读写辅助
def load_npz_poses(path: str | Path) -> dict[str, np.ndarray]:
    """读取 `pose_raw.npz` 里的 gt_3d_mm / pred_3d_mm / model_ids 等，allow_pickle=False。"""
    with np.load(Path(path), allow_pickle=False) as z:
        out = {k: z[k] for k in z.files}
    return out


def write_json(path: str | Path, obj: dict) -> None:
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def skeleton_dict() -> dict:
    return {
        "num_joints": 17,
        "joint_order": JOINT_NAMES,
        "joint_display_name": [JOINT_DISPLAY[n] for n in JOINT_NAMES],
        "root_id": ROOT_ID,
        "left_ids": LEFT_IDS,
        "right_ids": RIGHT_IDS,
        "edges": [list(e) for e in EDGES],
        "edge_semantics": "edges[i] = [child, parent]，父子相邻为一根骨骼；"
                          "与 src/models/blocks.py PARENTS_17 严格一致",
        "hop_policy": "骨骼跳数（bone hop）仅用于图偏置先验，不参与误差计算",
        "relation_to_native_3dhp": (
            "MPI-INF-3DHP 原始序 [head_top, neck, r_sho, r_elb, r_wri, l_sho, l_elb, l_wri, "
            "r_hip, r_knee, r_ankle, l_hip, l_knee, l_ankle, pelvis, spine, head] 经 "
            "src/data/joint_protocol.py 的 THREE_DHP_NATIVE_TO_PROTOCOL 置换为本表顺序；"
            "thorax 由双肩中点构造，无原生对应点"),
    }


def coordinate_system_dict() -> dict:
    return {
        "units": "millimeter (mm)",
        "frame": "骨盆根相对（root-relative）：所有坐标已减去关节 0（pelvis）",
        "gt_construction": "3DHP 原生 17 关节 → 内部协议序 → root-relative（骨盆平移到原点）",
        "pred_construction": "模型输出 ×1000 得毫米，保存在 pred_3d_mm_raw；"
                             "实测模型原始输出的骨盆并不在原点（每帧存在整体平移，"
                             "量级 0.4–1.1 m），因此绘图与误差统一使用施加骨盆平移后的 "
                             "pred_3d_mm（= raw − raw[pelvis]），与 vnext2 评价口径一致",
        "evaluation_transform": "评价前再显式做一次 root 对齐（对已 root-relative 数据为幂等操作）",
        "procrustes_policy": "本可视化禁止 Procrustes / 尺度 / 旋转拟合；P-MPJPE 只在指标表中出现，"
                             "不参与任何逐关节误差或图注数字",
        "flip_tta": "推理时 x 取反并交换左右关节，输出再反变换后与原始分支取平均（vnext2）",
        "axes_direction": "未记录的轴方向不猜测；3D 面板以数据实际分布固定范围并以同一"
                          "视角/正交投影绘制，方向约定见 render_config.json",
        "camera_intrinsics": "不可得（无 RGB 原件与相机标定），不提供、不虚构",
    }


def image_transform_dict(seq: str) -> dict:
    w, h = IMAGE_SIZES[seq]
    return {
        "sequence_id": seq,
        "original_image_size": {"width": w, "height": h},
        "size_source": "src/data/three_dhp.py 的 normalize_screen_coordinates 调用参数",
        "size_verified_against_pixels": False,
        "normalization": "xy_n = xy / width * 2 - [1, height/width]",
        "inverse": "xy = (xy_n + [1, height/width]) * width / 2",
        "crop_box": None, "resize": None, "flip": None, "distortion": None,
        "order_of_operations": ["原始像素 2D 标注", "normalize(width,height)", "模型输入"],
        "unknowns": ["无 RGB 原件，无法核对标注与图像是否为同帧同分辨率",
                     "无相机内外参，无法做透视一致性检查"],
    }
