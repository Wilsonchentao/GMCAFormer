"""3D 姿态评估指标。

口径与 STCFormer / P-STMO / DDCEFormer 在 3DHP 上的报告一致：
  * MPJPE   —— 根关节对齐后的平均关节位置误差 (mm)
  * P-MPJPE —— Procrustes 对齐后的平均关节位置误差 (mm)
  * PCK@150 —— Procrustes 对齐后误差 < 150 mm 的关节比例 (%)
  * AUC     —— [0, 150] mm 上 PCK 曲线的面积 (%)
"""

from __future__ import annotations

import numpy as np

PCK_THRESHOLD = 150.0


def _as_np(x):
    return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)


def mpjpe(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    """逐帧 MPJPE (mm)。pred/target 形状 (..., J, 3)。"""
    pred, target = _as_np(pred), _as_np(target)
    # 根关节对齐（joint 0 为骨盆）
    pred = pred - pred[..., :1, :]
    target = target - target[..., :1, :]
    return np.linalg.norm(pred - target, axis=-1).mean(axis=-1)


def _procrustes_align(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    """对 pred 做刚体（相似）变换使其最佳匹配 target，返回逐帧逐关节误差 (N, J)。

    pred/target 形状 (N, J, 3)。
    """
    pred, target = _as_np(pred), _as_np(target)
    if pred.ndim == 2:
        pred, target = pred[None], target[None]
    p = pred - pred.mean(axis=1, keepdims=True)
    t = target - target.mean(axis=1, keepdims=True)
    cov = np.einsum("nji,njk->nik", p, t)              # (N, 3, 3) = p^T t
    u, s, vt = np.linalg.svd(cov)                      # cov = U diag(s) V^T
    det = np.linalg.det(u) * np.linalg.det(vt)
    diag = np.ones((pred.shape[0], 3))
    diag[det < 0, 2] = -1.0
    # 最小二乘闭式解 R = U D V^T（使 ||p R - t|| 最小）。
    # 旧实现写成 V D U^T，即 R 的转置，导致"把预测旋转后再对齐"变成反向旋转，
    # 对齐后误差反而大于根对齐误差（P-MPJPE 曾出现 34.28 > MPJPE 24.01 的悖论）。
    r = u @ (diag[:, :, None] * np.eye(3)[None]) @ vt
    denom = (np.linalg.norm(p, axis=(1, 2)) ** 2) + 1e-12
    scale = (s * diag).sum(axis=1) / denom                      # (N,)
    aligned = scale[:, None, None] * np.einsum("nij,njk->nik", p, r) + target.mean(axis=1, keepdims=True)
    return np.linalg.norm(aligned - target, axis=-1)


def p_mpjpe(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    """逐帧 Procrustes 对齐后的平均关节误差 (mm)。"""
    pred, target = _as_np(pred), _as_np(target)
    flat_p = pred.reshape(-1, pred.shape[-2], pred.shape[-1])
    flat_t = target.reshape(-1, target.shape[-2], target.shape[-1])
    errs = np.stack([_procrustes_align(p, t).mean() for p, t in zip(flat_p, flat_t)])
    return errs.reshape(pred.shape[:-2])


def pck_auc(errors: np.ndarray, threshold: float = PCK_THRESHOLD) -> float:
    """PCK 曲线的 AUC（%），errors 为逐关节误差 (..., J)。"""
    e = _as_np(errors).reshape(-1)
    threshs = np.linspace(0, threshold, 31)
    pcks = [(e <= t).mean() for t in threshs]
    return float(np.mean(pcks) * 100.0)


def pck(errors: np.ndarray, threshold: float = PCK_THRESHOLD) -> float:
    e = _as_np(errors).reshape(-1)
    return float((e <= threshold).mean() * 100.0)


class MetricAccumulator:
    """按序列累积误差，支持逐关节与逐序列细分。

    口径说明（重要，2026-11-07 修正）：
      * MPJPE / PCK / AUC 一律基于**根对齐**误差（与文献 STCFormer、P-STMO 的报告
        方式一致：其 PCK/AUC 满足 AUC ≈ 1 - MPJPE/150，说明未做 Procrustes）。
      * 仅 P-MPJPE 使用 Procrustes 对齐误差。
      此前 PCK/AUC 取自 Procrustes 误差，且 `_procrustes_align` 的旋转矩阵写成了
      转置（R 用了 V D U^T），导致对齐后误差反而变大（P-MPJPE 34.28 > MPJPE 24.01
      这一悖论即由此而来），使 PCK/AUC 被系统性低估约 6 个百分点。
    """

    def __init__(self, num_joints: int = 17):
        self.num_joints = num_joints
        self.mpjpe_sum = 0.0
        self.mpjpe_n = 0
        self.root_errors: list[np.ndarray] = []        # 根对齐误差（供 PCK / AUC）
        self.procrustes_errors: list[np.ndarray] = []  # Procrustes 误差（仅供 P-MPJPE）
        self.per_joint_err_sum = np.zeros(num_joints)
        self.per_joint_n = 0
        self.per_seq: dict[str, list[float]] = {}

    def update(self, pred: np.ndarray, target: np.ndarray, seq_names: list[str] | None = None,
               valid: np.ndarray | None = None):
        """valid: (B, T) 逐帧有效性掩码（1 = 计入统计）。"""
        pred, target = _as_np(pred), _as_np(target)
        p = pred - pred[..., :1, :]
        t = target - target[..., :1, :]
        err = np.linalg.norm(p - t, axis=-1)          # (B, T, J)

        if valid is not None:
            m = _as_np(valid).astype(np.float32)[..., None]   # (B, T, 1)
        else:
            m = np.ones_like(err[..., :1], dtype=np.float32)

        self.mpjpe_sum += float((err * m).sum())
        self.mpjpe_n += float(m.sum()) * err.shape[-1]
        self.per_joint_err_sum += (err * m).sum(axis=(0, 1))
        self.per_joint_n += float(m.sum())

        for b in range(pred.shape[0]):
            if seq_names is not None:
                name = seq_names[b]
                if isinstance(name, (list, tuple)):     # H36M 批量返回 (subject, action) 元组
                    name = "_".join(str(v) for v in name)
                self.per_seq.setdefault(str(name), []).append(float(err[b].mean()))
            if valid is not None:
                keep = _as_np(valid)[b] > 0
                if keep.sum() == 0:
                    continue
                pb, tb = pred[b][keep], target[b][keep]
            else:
                pb, tb = pred[b], target[b]
            # 根对齐误差（PCK / AUC 的口径）与 Procrustes 误差（P-MPJPE 的口径）分开存
            self.root_errors.append(np.linalg.norm((pb - pb[:, :1]) - (tb - tb[:, :1]), axis=-1))
            self.procrustes_errors.append(_procrustes_align(pb, tb))

    def summary(self) -> dict:
        pe = (np.concatenate(self.procrustes_errors, axis=0)
              if self.procrustes_errors else np.zeros((1, self.num_joints)))
        re_ = (np.concatenate(self.root_errors, axis=0)
               if self.root_errors else np.zeros((1, self.num_joints)))
        return {
            "MPJPE": self.mpjpe_sum / max(1, self.mpjpe_n),
            "P-MPJPE": float(pe.mean()),
            "PCK": pck(re_),
            "AUC": pck_auc(re_),
            "per_joint_MPJPE": (self.per_joint_err_sum / max(1, self.per_joint_n)).tolist(),
            "per_seq_MPJPE": {k: float(np.mean(v)) for k, v in self.per_seq.items()},
        }
