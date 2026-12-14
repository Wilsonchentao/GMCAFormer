"""谱混合核（Spectral Mixture Kernel, SMK）。

设计动机（可解释的时间流）：
    时空姿态 Transformer 的时间流通常由自注意力或 EMA 平滑构成，二者的频率
    响应都是隐式的、不可直接查阅的。当误差集中在运动爆发帧（高频内容）时，
    无法回答"时间流到底保留了多少高频"。

    SMK 把时间流显式改写为一组**有解析频率响应**的滤波器：
        恒等 I          —— 无损通路（保留全部频段，含 Nyquist）
        低通 EMA_τ      —— τ ∈ {2, 8, 40}
        带通 DoG(a,b)   —— EMA_a − EMA_b，直流增益恒为 0
    每个通道的输出再经逐通道可学增益 g_k 与由运动强度 κ 调度的混合权重 w_k
    加权求和。整个时间流因此变成"滤波器组 + 调度器"，其混合权重可直接导出
    等效频率响应，用于误差功率谱分析与论文图。

实现要点：
    * 双向 EMA（前向 + 反向递归），零相位，无群延迟；
    * 用截断指数卷积核（长度 3τ）实现，可并行、无递归；
    * DoG 在 f=0 处增益精确为 0，构成真正的零直流带通；
    * 逐通道 RMS 归一化后再混合，避免尺度大的通道垄断 softmax；
    * 混合网络末层零初始化 —— 训练起点为均匀混合，等价于"平均所有频段"。
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ------------------------------------------------------------------ 滤波器
def ema_kernel(tau: float, length: int) -> torch.Tensor:
    """长度为 length 的归一化指数核（DC 增益 = 1）。"""
    alpha = 1.0 - math.exp(-1.0 / tau)
    t = torch.arange(length, dtype=torch.float32)
    ker = alpha * torch.pow(1.0 - alpha, t)
    return ker / ker.sum()


def ema_filter(x: torch.Tensor, tau: float) -> torch.Tensor:
    """双向零相位 EMA。x: (N, T, D)。"""
    N, T, D = x.shape
    L = max(3, min(int(3 * tau), T if T % 2 else T - 1))
    if L % 2 == 0:
        L -= 1
    ker = ema_kernel(tau, L).to(x.device, x.dtype)
    w = ker.view(1, 1, L).expand(D, 1, L)              # 深度可分离
    pad = L // 2

    def _fwd(v: torch.Tensor) -> torch.Tensor:
        # replicate 边界：零填充会在序列两端人为衰减，污染 DC 增益与边界帧
        vp = F.pad(v.transpose(1, 2), (pad, pad), mode="replicate")
        return F.conv1d(vp, w, groups=D).transpose(1, 2)

    fwd = _fwd(x)
    bwd = _fwd(x.flip(1)).flip(1)
    return 0.5 * (fwd + bwd)


class SpectralFilterBank(nn.Module):
    """恒等 + 低通 EMA + DoG 带通，组成 K 个通道。"""

    #: τ 的上限受窗口长度约束（T=81）：3τ 超过窗宽时截断会引起响应失真，
    #: 故低通取 {2, 8, 24}、带通取 {(4,12),(6,20),(12,32)}，全部落在可分辨范围内。
    def __init__(self, taus=(2.0, 8.0, 24.0), dogs=((4.0, 12.0), (6.0, 20.0), (12.0, 32.0))):
        super().__init__()
        self.taus = tuple(taus)
        self.dogs = tuple(dogs)
        self.K = 1 + len(self.taus) + len(self.dogs)
        self.names = (["identity"] + [f"lowpass_tau{int(t)}" for t in self.taus]
                      + [f"bandpass_dog{int(a)}_{int(b)}" for a, b in self.dogs])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (N, T, D) -> (N, T, K, D)，每个通道已做逐通道 RMS 归一化。"""
        outs = [x]
        for t in self.taus:
            outs.append(ema_filter(x, t))
        for a, b in self.dogs:
            outs.append(ema_filter(x, a) - ema_filter(x, b))
        stack = torch.stack(outs, dim=2)               # (N, T, K, D)
        # 逐 (样本, 通道, 维) 在时间上归一化：消除通道间尺度差，使 softmax 只反映"取舍"
        rms = stack.pow(2).mean(dim=1, keepdim=True).sqrt() + 1e-6
        return stack / rms


# ------------------------------------------------------------------ 轻量注意力
class LightAttention(nn.Module):
    """低频补偿用的轻量自注意力：q/k 共享投影，2 头。"""

    def __init__(self, dim: int, num_heads: int = 2):
        super().__init__()
        self.h = num_heads
        self.dh = dim // num_heads
        self.qk = nn.Linear(dim, 2 * dim)
        self.v = nn.Linear(dim, dim)
        self.proj = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, T, D = x.shape
        qk = self.qk(self.norm(x)).reshape(N, T, 2, self.h, self.dh).permute(2, 0, 3, 1, 4)
        q, k = qk[0], qk[1]
        v = self.v(x).reshape(N, T, self.h, self.dh).transpose(1, 2)
        a = (q @ k.transpose(-2, -1)) / math.sqrt(self.dh)
        out = (a.softmax(dim=-1) @ v).transpose(1, 2).reshape(N, T, D)
        return self.proj(out)


# ------------------------------------------------------------------ SMK 块
class SMKBlock(nn.Module):
    """谱混合核时间块：滤波器组混合 + 轻量注意力 + MLP。"""

    def __init__(self, dim: int, num_heads: int = 2, mlp_ratio: float = 2.0,
                 drop: float = 0.0, use_light_attn: bool = True):
        super().__init__()
        self.bank = SpectralFilterBank()
        K = self.bank.K
        self.gain = nn.Parameter(torch.ones(K, dim))
        # 调度器：κ -> 混合权重（末层零初始化 => 起点均匀混合）
        self.mix = nn.Sequential(nn.Linear(1, 32), nn.GELU(), nn.Linear(32, K))
        nn.init.zeros_(self.mix[-1].weight)
        nn.init.zeros_(self.mix[-1].bias)
        self.norm_mix = nn.LayerNorm(dim)
        self.light = LightAttention(dim, num_heads) if use_light_attn else None
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)), nn.GELU(), nn.Dropout(drop),
            nn.Linear(int(dim * mlp_ratio), dim), nn.Dropout(drop))

    def forward(self, x: torch.Tensor, kappa: torch.Tensor | None = None) -> torch.Tensor:
        """x: (N, T, D)；kappa: (N, T, 1) 或 None（None 时权重为均匀）。"""
        feats = self.bank(x)                           # (N, T, K, D)
        if kappa is None:
            w = torch.full((x.shape[0], x.shape[1], self.bank.K),
                           1.0 / self.bank.K, device=x.device, dtype=x.dtype)
        else:
            w = torch.softmax(self.mix(kappa), dim=-1)  # (N, T, K)
        y = (feats * self.gain[None, None] * w.unsqueeze(-1)).sum(dim=2)
        h = x + self.norm_mix(y)
        if self.light is not None:
            h = h + self.light(h)
        h = h + self.mlp(self.norm2(h))
        return h

    @torch.no_grad()
    def mixing_weights(self, kappa: torch.Tensor) -> torch.Tensor:
        """导出混合权重，供可解释性分析（可画 κ → 频段权重的曲线）。"""
        return torch.softmax(self.mix(kappa), dim=-1)
