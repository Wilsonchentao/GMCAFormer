"""eval_vnext_v2：三掩码语义修正版评价器（Stage D · P0.1）。

相对 `eval_vnext.py`(vnext-20261206) 的**唯一改动是语义与计数**：

| 项 | vnext | v2 |
|---|---|---|
| padding 判定 | 用 `valid==0` 反推（错） | 由 `start+t >= seq_len` 独立判定 |
| n_original_frames | 写成 n_valid_frames（错） | 独立的 is_original 计数 |
| n_padded_frames | `(valid==0).sum()`（错，混入无标注帧） | 只数 is_padding |
| 原始但无标注的帧 | 被计入 padding | 单列 n_original_invalid_frames |
| 评价掩码 | valid | is_original AND annotation_valid |

设计约束（不得违反）：
  * 掩码**不得**由坐标是否重复/是否为零反推，也不得由 annotation_valid 反推 padding。
  * 三类位置互斥且并集 = 全部窗口位置；每原始帧在非重叠协议下恰好被覆盖一次。
  * 空掩码不得伪造 0 误差，必须显式报错。
  * 四指标数学定义与冻结实现 `src/eval/metrics.py` 一致（该文件只读、不修改），
    另用本文件内的**独立参考实现**交叉核对，容差预先声明，不事后放宽。

协议：P-3dhp81-fp32-flipTTA-vnext2
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from src.eval import metrics as M  # noqa: E402  只读引用，不改动
from src.data.joint_protocol import PROTOCOL_JOINTS  # noqa: E402

VERSION = "vnext2-20261206"
PROTOCOL_ID = "P-3dhp81-fp32-flipTTA-vnext2"
SELF_PATH = Path(__file__).resolve()
SELF_SHA256 = hashlib.sha256(SELF_PATH.read_bytes()).hexdigest()
METRICS_SHA256 = hashlib.sha256((ROOT / "src/eval/metrics.py").read_bytes()).hexdigest()
JOINT_NAMES = list(PROTOCOL_JOINTS)

# 预先声明的容差（写入 EVALUATOR_PROTOCOL_LOCK.json，事后不得放宽）
TOLERANCES = {
    "mpjpe_vs_independent_abs_mm": 1e-6,     # float64 参考实现，同公式同数据
    "pmpjpe_vs_independent_rel": 1e-6,       # SVD 路径 vs Horn 四元数路径的数值差
    "pck_equal_threshold_abs_pct": 1e-12,
    "auc_vs_independent_abs_pct": 1e-9,
    "mask_consistency_abs": 0,               # 计数必须精确相等
    # vnext↔v2 一致性：按量级分层，理由见 EVALUATOR_PROTOCOL_LOCK.json
    "vnext_parity_global_mm_abs": 1e-6,      # 全局：24888 帧累加，float32 输入 + float64 累加
    # 逐序列：vnext 在 float32 数组上 .mean()，v2 在 float64 上 sum/n。
    # 28 mm 量级 float32 的 1 ulp = 28 × 1.19e-7 ≈ 3.3e-6 mm，实测差正是这个量级，
    # 故容差取 5e-6（≈1.5 ulp），这已是该精度下数值可分辨的下界。
    "vnext_parity_perseq_mm_abs": 5e-6,
    # PCK/AUC 在 98.4% 量级，float32 的 1 ulp ≈ 1.2e-5 %；实测逐序列差 ≤5e-7 %，
    # 故 1e-5 % 已是可分辨下界（这不是"计数型指标就该完全相等"，聚合仍走 float32 mean）
    "vnext_parity_perseq_pct_abs": 1e-5,
    "vnext_parity_float32_recompute_mm_abs": 1e-6,   # 用 float32 路径复算 vnext 值
}


def build_masks(start: int, seq_len: int, chunk_length: int,
                annotation_valid: np.ndarray | None) -> dict:
    """由窗口索引 + 序列真实长度 + 标注有效性，构造三类互斥位置掩码。

    参数
    ----
    start : 该窗口在整段序列中的起始帧号
    seq_len : 该序列的真实帧数
    chunk_length : 窗口长度 T
    annotation_valid : (T,) 或 None；1 表示该帧有 3D 标注

    返回 dict：is_original / is_padding / annotation_valid / eval_mask（均为 bool (T,)）
    """
    t = np.arange(chunk_length)
    global_idx = start + t
    # padding 完全由"是否越出序列真实长度"判定，与坐标、与标注均无关
    is_original = global_idx < seq_len
    is_padding = ~is_original

    if annotation_valid is None:
        ann = is_original.copy()          # 无掩码时：原始帧即有效（显式声明，不隐式反推）
    else:
        ann = np.asarray(annotation_valid, dtype=bool).reshape(-1)[:chunk_length]
        if ann.shape[0] < chunk_length:
            raise ValueError(f"annotation_valid 长度 {ann.shape[0]} < T={chunk_length}")
        # 标注只可能落在原始帧上；padding 位置的标注一律无效
        ann = ann & is_original

    eval_mask = is_original & ann
    return {"is_original": is_original, "is_padding": is_padding,
            "annotation_valid": ann, "eval_mask": eval_mask}


class AccumulatorV2:
    """三掩码累加器。计数与指标分离，计数错误不得被指标掩盖。"""

    def __init__(self, num_joints: int = 17):
        self.num_joints = num_joints
        self.n_windows = 0
        self.n_window_positions = 0
        self.n_original_frames = 0
        self.n_padded_frames = 0
        self.n_original_invalid_frames = 0
        self.n_valid_frames = 0
        self.n_evaluated_joint_frames = 0
        self.mpjpe_err_sum = 0.0            # mm·关节
        self.proc_err_sum = 0.0             # mm·关节
        self.per_joint_err_sum = np.zeros(num_joints)
        self.per_seq: dict[str, dict] = {}
        self.frame_ids: dict[str, set] = {}   # 用于"每原始帧恰好一次"断言
        self.duplicate_frames: list[tuple] = []

    def update(self, pred, target, seq_names, starts, seq_lengths,
               annotation_valid=None):
        pred = M._as_np(pred).astype(np.float64)
        target = M._as_np(target).astype(np.float64)
        B, T = pred.shape[0], pred.shape[1]
        J = pred.shape[-2]
        self.n_windows += B

        for b in range(B):
            name = seq_names[b]
            if isinstance(name, (list, tuple)):
                name = "_".join(str(x) for x in name)
            name = str(name)
            start = int(starts[b])
            L = int(seq_lengths[name])
            av = None if annotation_valid is None else M._as_np(annotation_valid)[b]
            mk = build_masks(start, L, T, av)

            self.n_window_positions += T
            self.n_original_frames += int(mk["is_original"].sum())
            self.n_padded_frames += int(mk["is_padding"].sum())
            self.n_original_invalid_frames += int(
                (mk["is_original"] & ~mk["annotation_valid"]).sum())
            self.n_valid_frames += int(mk["eval_mask"].sum())

            # 每原始帧恰好被覆盖一次（非重叠协议），帧 ID 唯一性在这里强制
            ids = (start + np.arange(T))[mk["is_original"]]
            seen = self.frame_ids.setdefault(name, set())
            dup = [int(i) for i in ids if int(i) in seen]
            if dup:
                self.duplicate_frames.append((name, dup[:5]))
            seen.update(int(i) for i in ids)

            d = self.per_seq.setdefault(name, {
                "n_windows": 0, "n_window_positions": 0, "seq_len": L,
                "n_original_frames": 0, "n_padded_frames": 0,
                "n_original_invalid_frames": 0, "n_valid_frames": 0,
                "mpjpe_sums": [], "proc_errs": [], "root_errs": []})
            d["seq_len"] = L
            d["n_windows"] += 1
            d["n_window_positions"] += T
            d["n_original_frames"] += int(mk["is_original"].sum())
            d["n_padded_frames"] += int(mk["is_padding"].sum())
            d["n_original_invalid_frames"] += int(
                (mk["is_original"] & ~mk["annotation_valid"]).sum())
            d["n_valid_frames"] += int(mk["eval_mask"].sum())

            keep = mk["eval_mask"]
            if keep.sum() == 0:
                continue
            pb = pred[b][keep]     # (n, J, 3)
            tb = target[b][keep]
            # 根对齐（footnote: 关节 0 = pelvis）
            pr = pb - pb[:, :1, :]
            tr = tb - tb[:, :1, :]
            err = np.linalg.norm(pr - tr, axis=-1)          # (n, J)
            self.mpjpe_err_sum += float(err.sum())
            self.per_joint_err_sum += err.sum(axis=0)
            d["mpjpe_sums"].append(float(err.sum()))
            d["root_errs"].append(err)

            pe = _procrustes_err(pb, tb)                     # (n, J)
            self.proc_err_sum += float(pe.sum())
            d["proc_errs"].append(pe)

        self.n_evaluated_joint_frames = int(self.n_valid_frames * J)
        return self

    # ---- 断言 ----
    def check_counts(self) -> dict:
        ok_sum = self.n_original_frames + self.n_padded_frames == self.n_window_positions
        ok_inv = (self.n_original_invalid_frames + self.n_valid_frames
                  <= self.n_original_frames)
        ok_valid = self.n_evaluated_joint_frames == self.n_valid_frames * self.num_joints
        return {"positions_equal_original_plus_padding": bool(ok_sum),
                "invalid_plus_valid_le_original": bool(ok_inv),
                "joint_frames_equal_valid_times_joints": bool(ok_valid),
                "duplicate_frames": self.duplicate_frames,
                "ok": bool(ok_sum and ok_inv and ok_valid and not self.duplicate_frames)}

    def summary(self) -> dict:
        if self.n_valid_frames == 0:
            raise RuntimeError("n_valid_frames=0：空掩码不得伪造误差")
        chk = self.check_counts()
        if not chk["ok"]:
            raise RuntimeError(f"掩码计数不自洽：{chk}")
        mp = self.mpjpe_err_sum / (self.n_valid_frames * self.num_joints)
        pp = self.proc_err_sum / (self.n_valid_frames * self.num_joints)
        root_all = np.concatenate([np.concatenate(d["root_errs"])
                                   for d in self.per_seq.values() if d["root_errs"]])
        out = {
            "MPJPE": float(mp), "P-MPJPE": float(pp),
            "PCK": M.pck(root_all), "AUC": M.pck_auc(root_all),
            "per_joint_MPJPE": (self.per_joint_err_sum
                                / (self.n_valid_frames)).tolist(),
            "accounting": {
                "n_windows": self.n_windows,
                "n_window_positions": self.n_window_positions,
                "n_original_frames": self.n_original_frames,
                "n_padded_frames": self.n_padded_frames,
                "n_original_invalid_frames": self.n_original_invalid_frames,
                "n_valid_frames": self.n_valid_frames,
                "n_evaluated_joint_frames": self.n_evaluated_joint_frames,
            },
            "per_seq": {}, "joint_names": JOINT_NAMES,
            "evaluator_version": VERSION, "protocol_id": PROTOCOL_ID,
            "evaluator_sha256": SELF_SHA256, "metrics_module_sha256": METRICS_SHA256,
            "count_checks": chk,
        }
        for name, d in self.per_seq.items():
            nv = d["n_valid_frames"]
            out["per_seq"][name] = {
                "n_windows": d["n_windows"], "seq_len": d["seq_len"],
                "n_window_positions": d["n_window_positions"],
                "n_original_frames": d["n_original_frames"],
                "n_padded_frames": d["n_padded_frames"],
                "n_original_invalid_frames": d["n_original_invalid_frames"],
                "n_valid_frames": nv,
                "MPJPE": (float(sum(d["mpjpe_sums"]) / (nv * self.num_joints))
                          if nv else None),
                "P-MPJPE": (float(np.concatenate(d["proc_errs"]).mean())
                            if d["proc_errs"] else None),
                "PCK": (M.pck(np.concatenate(d["root_errs"])) if d["root_errs"] else None),
                "AUC": (M.pck_auc(np.concatenate(d["root_errs"])) if d["root_errs"] else None),
            }
        return out


# ---------------- 独立参考实现（不调用 metrics.py） ----------------

def _procrustes_err(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    """逐帧 similarity Procrustes（含尺度、平移；det<0 时强制反射修正）。

    与 metrics._procrustes_align 数学等价但实现路径不同（Horn 四元数），
    用于交叉核对。返回 (n, J) 误差。
    """
    p = pred - pred.mean(axis=1, keepdims=True)
    t = target - target.mean(axis=1, keepdims=True)
    # Horn: 由 S = P^T Q 的 4x4 对称矩阵主特征向量得到最优旋转
    s = np.einsum("nij,nik->njk", p, t)          # (n,3,3) = sum p_i t_i^T
    n = p.shape[0]
    out = np.empty((n, p.shape[1]))
    for i in range(n):
        S = s[i]
        N = np.array([
            [S[0, 0] + S[1, 1] + S[2, 2], S[1, 2] - S[2, 1], S[2, 0] - S[0, 2], S[0, 1] - S[1, 0]],
            [S[1, 2] - S[2, 1], S[0, 0] - S[1, 1] - S[2, 2], S[0, 1] + S[1, 0], S[2, 0] + S[0, 2]],
            [S[2, 0] - S[0, 2], S[0, 1] + S[1, 0], -S[0, 0] + S[1, 1] - S[2, 2], S[1, 2] + S[2, 1]],
            [S[0, 1] - S[1, 0], S[2, 0] + S[0, 2], S[1, 2] + S[2, 1], -S[0, 0] - S[1, 1] + S[2, 2]],
        ], dtype=np.float64)
        w, V = np.linalg.eigh(N)
        q = V[:, np.argmax(w)]                   # (w, x, y, z)
        w0, x, y, z = q
        R = np.array([
            [w0 * w0 + x * x - y * y - z * z, 2 * (x * y - w0 * z), 2 * (x * z + w0 * y)],
            [2 * (x * y + w0 * z), w0 * w0 - x * x + y * y - z * z, 2 * (y * z - w0 * x)],
            [2 * (x * z - w0 * y), 2 * (y * z + w0 * x), w0 * w0 - x * x - y * y + z * z],
        ])
        # 尺度：最优 s = trace(D S)/||P||^2，用 SVD 的奇异值和更稳
        u_, sv_, vt_ = np.linalg.svd(S)
        det = np.linalg.det(u_) * np.linalg.det(vt_)
        sign = 1.0 if det >= 0 else -1.0
        scl = float(sv_[:2].sum() + sign * sv_[2]) / (float((p[i] ** 2).sum()) + 1e-12)
        # Horn 的 R 把 p 旋转到 t（列向量约定 R p ≈ t），因此对行向量用 p @ R.T
        aligned = scl * (p[i] @ R.T) + target[i].mean(axis=0, keepdims=True)
        out[i] = np.linalg.norm(aligned - target[i], axis=-1)
    return out


def ref_mpjpe(pred, target, mask=None):
    """独立 MPJPE：根对齐、逐关节、按掩码帧加权。"""
    p, t = np.asarray(pred, np.float64), np.asarray(target, np.float64)
    p = p - p[..., :1, :]
    t = t - t[..., :1, :]
    err = np.linalg.norm(p - t, axis=-1)         # (..., J)
    if mask is None:
        return float(err.mean())
    m = np.asarray(mask, bool)
    return float(err[m].mean())


def ref_pck_auc(errors, threshold=150.0):
    """独立 PCK/AUC：31 点 0..150 等距、<= 阈值计入、矩形均值积分。"""
    e = np.asarray(errors, np.float64).reshape(-1)
    ths = np.linspace(0.0, threshold, 31)
    pcks = np.array([(e <= th).mean() for th in ths])
    return float((e <= threshold).mean() * 100.0), float(pcks.mean() * 100.0)


# ---------------- 序列长度表与推理 ----------------

def load_sequence_lengths(data_root, dataset: str = "3dhp") -> dict:
    """从数据源读取测试序列真实帧数（只读调用，不修改 loader）。"""
    from src.data.three_dhp import TEST_SEQUENCES, load_3dhp
    if dataset != "3dhp":
        raise NotImplementedError(f"v2 目前仅支持 3dhp，收到 {dataset}")
    p3, _, _ = load_3dhp(data_root, train=False)
    return {s: int(p3[s].shape[0]) for s in TEST_SEQUENCES}


def evaluate_v2(model, loader, device, seq_lengths, flip_tta=True, fp32=True, dump=False):
    """返回 (summary, dump|None)。dump 保存逐窗口预测/GT/帧ID/掩码。"""
    import torch
    from src.data.three_dhp import JOINTS_LEFT, JOINTS_RIGHT

    model.eval()
    acc = AccumulatorV2()
    store = {"pred": [], "target": [], "eval_mask": [], "is_original": [],
             "ann_valid": [], "seq": [], "start": []} if dump else None
    with torch.no_grad():
        for batch in loader:
            x = batch["input_2D"].to(device)
            y = batch["target_3D"].to(device)
            if fp32:
                out = model(x)
                if flip_tta:
                    xf = x.clone()
                    xf[:, :, :, 0] *= -1
                    xf[:, :, JOINTS_LEFT + JOINTS_RIGHT] = xf[:, :, JOINTS_RIGHT + JOINTS_LEFT]
                    outf = model(xf)
                    outf[:, :, :, 0] *= -1
                    outf[:, :, JOINTS_LEFT + JOINTS_RIGHT] = outf[:, :, JOINTS_RIGHT + JOINTS_LEFT]
                    out = (out + outf) / 2
            else:
                with torch.autocast("cuda", dtype=torch.float16):
                    out = model(x)
                    if flip_tta:
                        xf = x.clone()
                        xf[:, :, :, 0] *= -1
                        xf[:, :, JOINTS_LEFT + JOINTS_RIGHT] = xf[:, :, JOINTS_RIGHT + JOINTS_LEFT]
                        outf = model(xf)
                        outf[:, :, :, 0] *= -1
                        outf[:, :, JOINTS_LEFT + JOINTS_RIGHT] = outf[:, :, JOINTS_RIGHT + JOINTS_LEFT]
                        out = (out + outf) / 2
            po = (out.float() * 1000.0).cpu().numpy()
            to = y.float().cpu().numpy()
            seqs = batch.get("seq")
            seqs = [s if isinstance(s, str) else "_".join(map(str, s)) for s in seqs]
            starts = batch.get("start")
            starts = [int(s) for s in (starts.tolist() if hasattr(starts, "tolist") else starts)]
            av = batch.get("valid")
            av = None if av is None else np.asarray(M._as_np(av), dtype=bool)
            acc.update(po, to, seqs, starts, seq_lengths, av)
            if dump:
                B, T = po.shape[:2]
                for b in range(B):
                    mk = build_masks(starts[b], seq_lengths[seqs[b]], T,
                                     None if av is None else av[b])
                    store["pred"].append(po[b].astype(np.float32))
                    store["target"].append(to[b].astype(np.float32))
                    store["eval_mask"].append(mk["eval_mask"])
                    store["is_original"].append(mk["is_original"])
                    store["ann_valid"].append(mk["annotation_valid"])
                    store["seq"].append(seqs[b])
                    store["start"].append(starts[b])
    res = acc.summary()
    if dump:
        d = {k: (v if k in ("seq", "start") else np.stack(v)) for k, v in store.items()}
        return res, d
    return res, None


def check_recoverable_v2(res: dict, tol: float = 1e-9) -> dict:
    """全局 MPJPE 必须能由逐序列有效帧加权还原（严格容差 1e-9 mm）。"""
    ps = {k: v for k, v in res["per_seq"].items() if v["n_valid_frames"]}
    n = sum(v["n_valid_frames"] for v in ps.values())
    if n == 0:
        raise RuntimeError("无有效帧，无法校验还原性")
    w = sum(v["MPJPE"] * v["n_valid_frames"] for v in ps.values()) / n
    return {"ok": abs(w - res["MPJPE"]) <= tol, "reconstructed": w,
            "reported": res["MPJPE"], "abs_diff": abs(w - res["MPJPE"]), "tolerance": tol}


def protocol_lock() -> dict:
    """冻结协议描述，供 EVALUATOR_PROTOCOL_LOCK.json。"""
    return {
        "protocol_id": PROTOCOL_ID, "evaluator_version": VERSION,
        "evaluator_path": str(SELF_PATH.relative_to(ROOT)),
        "evaluator_sha256": SELF_SHA256,
        "metrics_module_sha256": METRICS_SHA256,
        "frozen_inputs": ["T=81", "stride=81", "真实 2D 标注", "root-relative mm",
                          "17 关节含根", "FP32 推理", "flip TTA"],
        "separately_recorded": ["训练 AMP（fp16 autocast）不在推理口径内"],
        "masks": {"is_original": "start+t < seq_len", "is_padding": "start+t >= seq_len",
                  "annotation_valid": "数据集 valid 字段 AND is_original",
                  "eval_mask": "is_original AND annotation_valid"},
        "metrics": {
            "MPJPE": "根对齐后逐关节 L2，按有效帧×关节加权",
            "P-MPJPE": "逐帧 similarity Procrustes（旋转+尺度+平移，det<0 反射修正）",
            "PCK": "根对齐误差 <= 150 mm 的关节比例（%），等号计入",
            "AUC": "PCK 曲线在 [0,150] mm 上 31 点等距矩形均值（%）",
        },
        "aggregation": "逐序列按 n_valid_frames 加权；逐关节按 n_valid_frames 平均",
        "tolerances": TOLERANCES,
    }
