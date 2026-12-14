"""复合损失：位置 + 尺度归一化 + 速度 + 相位正则。

L = λ_p·L_p + λ_s·L_s + λ_v·L_v + λ_φ·L_φ

与 DDCEFormer 的前三项一致（继承），第四项为 PABFormer 新增的相位正则。
"""

from __future__ import annotations

import torch
import torch.nn as nn

# H36M/COCO 17 关节的父子关系（用于按骨长尺度归一化）
PARENTS = [-1, 0, 1, 2, 0, 4, 5, 0, 7, 8, 9, 8, 11, 12, 8, 14, 15]


def root_relative(x: torch.Tensor) -> torch.Tensor:
    return x - x[..., :1, :]


def joint_depth_weights(parents: list[int], base: float = 1.0,
                        per_depth: float = 0.35, max_weight: float = 3.0) -> torch.Tensor:
    """按运动链深度给关节加权：远端关节（腕、踝）权重更高，直接压制 MPJPE 大头。

    深度：pelvis=0, hip/spine=1, knee/neck=2, ankle/head/shoulder=3,
          elbow=4, wrist=5。权重 = base + per_depth * depth。
    动机（审稿意见）：逐关节误差中腕/踝达 57~63mm、肘/膝 34~43mm，而躯干仅 6~23mm；
    MPJPE 是简单平均，远端关节贡献了绝大部分误差。
    """
    depth = [0] * len(parents)
    for i, p in enumerate(parents):
        depth[i] = 0 if p < 0 else depth[p] + 1
    w = [min(base + per_depth * d, max_weight) for d in depth]
    return torch.tensor(w, dtype=torch.float32)


def wrist_speed_from_3d(y: torch.Tensor) -> torch.Tensor:
    """由 3D 真值的腕关节（协议序 13=L腕, 16=R腕）速度构造速度代理 (B, T)。"""
    B, T, J, _ = y.shape
    wrist = y[:, :, [13, 16], :]
    vel = (wrist[:, 1:] - wrist[:, :-1]).norm(dim=-1).mean(dim=-1)   # (B, T-1)
    return torch.nn.functional.pad(vel, (1, 0), mode="replicate")


def burst_frame_weights(y: torch.Tensor, tau: float = 6.0,
                        alpha: float = 1.0) -> torch.Tensor:
    """按腕速峰值帧构造 burst 帧权重：爆发帧附近权重 = 1 + alpha*φ，其余为 1。

    动机（审稿意见）：TS5/TS6 等复杂动作的 burst 帧误差显著更高（38~43mm），
    需要在这些高速度帧上施加更大的监督压力。
    """
    ws = wrist_speed_from_3d(y)
    B, T = ws.shape
    idx = ws.argmax(dim=1, keepdim=True)
    t = torch.arange(T, device=y.device).unsqueeze(0).expand(B, T)
    d = (t - idx.float()).abs()
    phi = torch.exp(-((d / tau) ** 2))
    return 1.0 + alpha * phi


def position_loss(pred: torch.Tensor, target: torch.Tensor,
                  joint_weights: torch.Tensor | None = None,
                  frame_weights: torch.Tensor | None = None) -> torch.Tensor:
    """L_p：根关节对齐后的平均关节位置误差，支持关节级与帧级加权。"""
    err = (root_relative(pred) - root_relative(target)).norm(dim=-1)   # (B, T, J)
    if joint_weights is not None:
        err = err * joint_weights.to(err.device).view(1, 1, -1)
    if frame_weights is not None:
        err = err * frame_weights.to(err.device).view(err.shape[0], err.shape[1], 1)
    return err.mean()


def scale_normalized_loss(pred: torch.Tensor, target: torch.Tensor,
                           eps: float = 1e-3) -> torch.Tensor:
    """L_s：按骨长尺度归一化的关节误差。

    每个关节的残差除以该帧对应的骨长（子节点到父节点的距离），
    使远离根部的关节不会因绝对位移大而主导损失。
    """
    tgt = root_relative(target)
    pred_r = root_relative(pred)
    J = pred.shape[-2]
    idx_p = torch.tensor([p for p in PARENTS[:J]], device=pred.device, dtype=torch.long)
    valid = idx_p >= 0
    parent = idx_p.clamp(min=0)
    scale = (tgt - tgt[..., parent, :]).norm(dim=-1)          # (B, T, J)
    scale = torch.where(valid, scale, torch.ones_like(scale))
    scale = scale.clamp(min=eps)
    err = (pred_r - tgt).norm(dim=-1)
    return (err / scale).mean()


def velocity_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """L_v：关节速度一致性误差。"""
    pv = pred[:, 1:] - pred[:, :-1]
    tv = target[:, 1:] - target[:, :-1]
    return (pv - tv).norm(dim=-1).mean()


def pseudo_phase(wrist_speed: torch.Tensor, tau: float = 6.0) -> torch.Tensor:
    """由腕关节速度峰值构造伪相位 φ̂_t（高斯型），形状 (B, T)。

    wrist_speed: (B, T)
    """
    B, T = wrist_speed.shape
    idx = wrist_speed.argmax(dim=1, keepdim=True)                # (B, 1)
    t = torch.arange(T, device=wrist_speed.device).unsqueeze(0).expand(B, T)
    d = (t - idx.float()).abs()
    return torch.exp(-((d / tau) ** 2))


def phase_loss(phi_pred: torch.Tensor, phi_target: torch.Tensor) -> torch.Tensor:
    """L_φ：相位分支与伪相位之间的二元交叉熵。"""
    p = phi_pred.clamp(1e-4, 1 - 1e-4)
    return -(phi_target * torch.log(p) + (1 - phi_target) * torch.log(1 - p)).mean()


class CompositeLoss(nn.Module):
    def __init__(self, lambda_p: float = 1.0, lambda_s: float = 0.5, lambda_v: float = 0.5,
                 lambda_phi: float = 0.1, use_scale: bool = True, use_velocity: bool = True,
                 use_phase: bool = True, joint_alpha: float = 0.0, burst_alpha: float = 0.0):
        super().__init__()
        self.lambda_p = lambda_p
        self.lambda_s = lambda_s
        self.lambda_v = lambda_v
        self.lambda_phi = lambda_phi
        self.use_scale = use_scale
        self.use_velocity = use_velocity
        self.use_phase = use_phase
        self.joint_alpha = joint_alpha
        self.burst_alpha = burst_alpha

    def forward(self, pred: torch.Tensor, target: torch.Tensor,
                phi_pred: torch.Tensor | None = None,
                phi_target: torch.Tensor | None = None,
                return_parts: bool = False):
        parts = {}
        jw = None
        if self.joint_alpha > 0:
            jw = joint_depth_weights(PARENTS, per_depth=self.joint_alpha)
        fw = None
        if self.burst_alpha > 0:
            fw = burst_frame_weights(target, alpha=self.burst_alpha)
        lp = position_loss(pred, target, joint_weights=jw, frame_weights=fw)
        parts["L_p"] = lp.detach()
        total = self.lambda_p * lp
        if self.use_scale:
            ls = scale_normalized_loss(pred, target)
            parts["L_s"] = ls.detach()
            total = total + self.lambda_s * ls
        if self.use_velocity:
            lv = velocity_loss(pred, target)
            parts["L_v"] = lv.detach()
            total = total + self.lambda_v * lv
        if self.use_phase and phi_pred is not None and phi_target is not None:
            lphi = phase_loss(phi_pred, phi_target)
            parts["L_φ"] = lphi.detach()
            total = total + self.lambda_phi * lphi
        if return_parts:
            return total, parts
        return total


def wrist_speed_from_2d(x: torch.Tensor) -> torch.Tensor:
    """由归一化 2D 输入计算腕关节速度代理 (B, T)。"""
    B, T, J, _ = x.shape
    wrist = x[:, :, [13, 16], :]        # 协议序：13=wri_L, 16=wri_R
    vel = (wrist[:, 1:] - wrist[:, :-1]).norm(dim=-1).mean(dim=-1)   # (B, T-1)
    vel = torch.nn.functional.pad(vel, (1, 0), mode="replicate")
    return vel
