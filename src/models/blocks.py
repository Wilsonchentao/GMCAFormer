"""注意力单元与 Transformer 块。

包含：
  * EMAAttention —— DDCEFormer 的增强多头注意力（EMA）
  * SpatialETB / TemporalETB —— 空间/时间增强 Transformer 块
  * CrossEnhancedBlock (C-ETB) —— 交叉增强融合块
  * FiLM 调制 —— 相位自适应带宽（PABFormer 的核心干预）

EMA 的三项设计（继承自 DDCEFormer, Neurocomputing 2026）：
  1. 查询/键压缩到 k·d_m，值扩张到 g·d_m（k、g 独立可调）
  2. 与注意力并行的 3×3 卷积局部通路，只保留卷积层
  3. 卷积分支只做局部几何补全，不承担非线性/全连接职责
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from .bands import BandPassSpectralAttention, GaborBandPath

#: 17 关节运动链的父节点索引（与 loss.py 的 PARENTS 一致）
PARENTS_17 = (-1, 0, 1, 2, 0, 4, 5, 0, 7, 8, 9, 8, 11, 12, 8, 14, 15)


def bone_hop_distance(num_joints: int = 17, parents: tuple[int, ...] = PARENTS_17) -> torch.Tensor:
    """关节间在骨架上"隔几跳"，返回 (J, J) 整数张量。

    相邻关节（父子）距离 1，同一肢体隔一跳距离 2，依此类推。
    用于把人体骨骼拓扑写成注意力偏置的先验初值。
    """
    idx = list(range(num_joints))
    dist = torch.full((num_joints, num_joints), float(num_joints), dtype=torch.float32)
    for j in idx:
        dist[j, j] = 0.0
    for j, p in enumerate(parents):
        if 0 <= p < num_joints:
            dist[j, p] = 1.0
            dist[p, j] = 1.0
    # Floyd–Warshall：17 个节点，O(J^3)=4913 次，构造期开销可忽略
    for k in idx:
        dist = torch.minimum(dist, dist[:, k].unsqueeze(1) + dist[k].unsqueeze(0))
    return dist


def permuted_graph_bias(num_joints: int = 17, decay: float = 0.6, seed: int = 0) -> torch.Tensor:
    """容量对照用的"同分布、无结构"偏置。

    与 ``bone_graph_bias`` 的取值分布完全一致（同一组 -k·decay 的对称矩阵），
    但非对角元素被随机置换——即**参数数量、数值分布、对称性都不变，
    只破坏"哪一对关节应该更近"这一拓扑对应关系**。

    用于回答审稿人最可能的质疑：增益是不是仅仅来自多出的 1156 个参数。
    """
    base = bone_graph_bias(num_joints, decay)
    iu = torch.triu_indices(num_joints, num_joints, offset=1)
    vals = base[iu[0], iu[1]].clone()
    g = torch.Generator().manual_seed(int(seed))
    vals = vals[torch.randperm(vals.numel(), generator=g)]
    out = torch.zeros_like(base)
    out[iu[0], iu[1]] = vals
    out[iu[1], iu[0]] = vals
    return out


def initial_joint_bias(bias_mode: str, num_joints: int = 17, decay: float = 0.6,
                       scale: float = 0.02, seed: int = 0) -> torch.Tensor:
    """按 bias_mode 生成 (J, J) 偏置初值。

    四种模式，语义完全不同，写论文时不要混用：

    * ``topo``  —— 骨骼跳数先验（本文方法）。
    * ``zero``  —— **零初始化**。这是真正的容量对照：参数量完全相同、起点对
      attention 零扰动，网络可以自由学任意 J×J 偏移。若 ``zero`` 也能拿到同样
      的增益，说明增益来自"多出的 1156 个参数"而不是拓扑先验。
    * ``randn`` —— 小幅随机初始化（σ=scale），介于 zero 与 free 之间，
      用于排除"只要非零初始扰动就有效"的解释。
    * ``free``  —— 跳数偏置的**取值多重集随机重排**。参数量与数值分布不变，
      但每个关节的注意力不再指向解剖邻居（实测期望跳数 3.97，topo 为 2.34；
      落在 ≤2 跳邻居上的权重 25%，topo 为 63%）。用于检验"结构"而非"容量"。
      注意：这一模式曾经看起来"把模型训崩"，后来查明原因是那批 run 误用了
      argparse 默认的 lr=4e-5（主条件是 1e-3）、且 aux-loss 权重为 0，
      与 bias 初始化无关。判定任何 bias_mode 的效果前，必须先核对
      config.json 里的 lr / joint_alpha / burst_alpha。
    """
    if bias_mode == "topo":
        return bone_graph_bias(num_joints, decay)
    if bias_mode == "free":
        return permuted_graph_bias(num_joints, decay, seed=seed)
    if bias_mode == "zero":
        return torch.zeros(num_joints, num_joints, dtype=torch.float32)
    if bias_mode == "randn":
        g = torch.Generator().manual_seed(int(seed))
        u = torch.randn(num_joints, num_joints, generator=g) * float(scale)
        out = torch.triu(u, diagonal=1)
        return out + out.T
    raise ValueError(f"未知 bias_mode: {bias_mode!r}")


#: hard-mask 档位的惩罚值。不要用 -inf：softmax 前若整行都是 -inf 会产出 NaN。
HARD_MASK_PENALTY = 1e4


def bone_graph_bias(num_joints: int = 17, decay: float = 0.6) -> torch.Tensor:
    """骨骼拓扑注意力偏置 (J, J)：跳数越远衰减越大。

    bias(j,i) = -decay * (hop(j,i) - 1)，hop>=1；对角为 0。
    以 0.6 / 跳 的速率衰减，两跳 -0.6、五跳 -2.4，softmax 后近似"只在局部肢体
    内强交互"。这是一份**可学习的先验初值**，不是硬掩码 —— 训练中被修改是允许的。

    ``decay=inf``（或任意非有限值）表示 hard-mask 极限：hop>1 的关节对一律
    -HARD_MASK_PENALTY，hop<=1 为 0，用于 γ sweep 的上端点。
    """
    hop = bone_hop_distance(num_joints)
    if math.isfinite(decay):
        bias = -decay * (hop - 1.0).clamp(min=0.0)
    else:
        bias = torch.where(hop > 1.0,
                           torch.full_like(hop, -HARD_MASK_PENALTY),
                           torch.zeros_like(hop))
    bias.fill_diagonal_(0.0)
    return bias


class Mlp(nn.Module):
    def __init__(self, dim: int, hidden: int | None = None, out: int | None = None,
                 drop: float = 0.0):
        super().__init__()
        hidden = hidden or dim * 2
        out = out or dim
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, out)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        return self.drop(self.fc2(self.drop(self.act(self.fc1(x)))))


class EMAAttention(nn.Module):
    """增强多头注意力：维度异质化 + 并行卷积局部通路。

    dim: 输入维度；num_heads: 头数
    k:  查询/键压缩比例（Q/K 维度 = k·dim）
    g:  值扩张比例（V 维度 = g·dim）
    """

    def __init__(self, dim: int, num_heads: int = 8, k: float = 0.75, g: float = 1.5,
                 qkv_bias: bool = True, attn_drop: float = 0.0, proj_drop: float = 0.0,
                 conv_kernel: int = 3, conv_enabled: bool = True, dw_conv: bool = False,
                 se_ratio: float = 0.0):
        super().__init__()
        assert dim % num_heads == 0, f"dim {dim} 必须能被 num_heads {num_heads} 整除"
        self.dim = dim
        self.num_heads = num_heads
        self.k, self.g = k, g
        self.dw_conv = dw_conv

        qk_dim = max(num_heads, int(round(k * dim)))
        v_dim = max(num_heads, int(round(g * dim)))
        # 维度必须能被头数整除
        qk_dim = (qk_dim // num_heads) * num_heads
        v_dim = (v_dim // num_heads) * num_heads
        self.qk_dim, self.v_dim = qk_dim, v_dim
        self.qk_head_dim = qk_dim // num_heads
        self.v_head_dim = v_dim // num_heads

        self.q = nn.Linear(dim, qk_dim, bias=qkv_bias)
        self.k_proj = nn.Linear(dim, qk_dim, bias=qkv_bias)
        self.v = nn.Linear(dim, v_dim, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(v_dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        self.conv_enabled = conv_enabled
        if conv_enabled:
            if dw_conv:
                # 深度可分离卷积：逐通道 3×1 + 1×1 点卷积，参数从 6.75·d² 降到约 2.25·d²
                self.dw = nn.Conv2d(v_dim, v_dim, kernel_size=(conv_kernel, 1),
                                    padding=(conv_kernel // 2, 0), groups=v_dim, bias=True)
                self.pw = nn.Conv2d(v_dim, v_dim, kernel_size=1, bias=False)
            else:
                self.conv = nn.Conv2d(v_dim, v_dim, kernel_size=(conv_kernel, 1),
                                      padding=(conv_kernel // 2, 0), bias=True)

        # Squeeze-and-Excitation：极轻量的通道重标定，补回深度可分离卷积损失的跨通道交互
        self.se = None
        if se_ratio > 0:
            hidden = max(v_dim // int(se_ratio), 8)
            self.se = nn.Sequential(
                nn.Linear(v_dim, hidden), nn.ReLU(inplace=True),
                nn.Linear(hidden, v_dim), nn.Sigmoid())

        self.last_attn: torch.Tensor | None = None

    def _compute(self, h_q, h_k, h_v):
        N, L, _ = h_q.shape
        q = self.q(h_q).reshape(N, L, self.num_heads, self.qk_head_dim).transpose(1, 2)
        k = self.k_proj(h_k).reshape(N, L, self.num_heads, self.qk_head_dim).transpose(1, 2)
        v = self.v(h_v).reshape(N, L, self.num_heads, self.v_head_dim).transpose(1, 2)
        attn = (q @ k.transpose(-2, -1)) / math.sqrt(self.qk_head_dim)
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        out = (attn @ v).transpose(1, 2).reshape(N, L, self.v_dim)
        if self.conv_enabled:
            # 卷积分支只保留卷积层：与注意力输出在 V 维度（g·d_m）上直接相加，
            # 不引入额外的全连接，再统一投影回模型维度。
            # (N, L, heads, head_dim) -> (N, heads*head_dim, L, 1)
            conv_in = v.permute(0, 2, 3, 1).reshape(N, self.v_dim, L, 1)
            if self.dw_conv:
                conv_out = self.pw(self.dw(conv_in)).reshape(N, self.v_dim, L).transpose(1, 2)
            else:
                conv_out = self.conv(conv_in).reshape(N, self.v_dim, L).transpose(1, 2)
            out = out + conv_out
        if self.se is not None:
            # SE：沿序列维度做全局平均池化得到通道权重，重标定 V 通道
            scale = self.se(out.mean(dim=1))          # (N, v_dim)
            out = out * scale.unsqueeze(1)
        out = self.proj_drop(self.proj(out))
        self.last_attn = attn.detach()
        return out, attn

    def forward(self, x: torch.Tensor, return_attn: bool = False):
        """x: (N, L, dim) -> (N, L, dim)"""
        out, attn = self._compute(x, x, x)
        if return_attn:
            self.last_attn = attn.detach()
        return out


class FiLM(nn.Module):
    """逐帧 FiLM 调制：gamma(phi) ⊙ x + beta(phi)。"""

    def __init__(self, dim: int, hidden: int = 64):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(1, hidden), nn.GELU(), nn.Linear(hidden, 2 * dim))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, x: torch.Tensor, phi: torch.Tensor) -> torch.Tensor:
        """x: (N, L, dim)；phi: (N, L, 1)"""
        gamma, beta = self.mlp(phi).chunk(2, dim=-1)
        return x * (1.0 + gamma) + beta


class Block(nn.Module):
    """标准 Transformer 块（pre-norm），支持可选的 FiLM 调制 Q/K。"""

    def __init__(self, dim: int, num_heads: int = 8, mlp_ratio: float = 2.0,
                 qkv_bias: bool = True, drop: float = 0.0, attn_drop: float = 0.0,
                 norm_layer=nn.LayerNorm, ema_k: float = 0.75, ema_g: float = 1.5,
                 use_ema: bool = True, conv_enabled: bool = True, use_film: bool = False,
                 use_bp: bool = False, band_gate: bool = True, use_film_v: bool = False,
                 dw_conv: bool = False, se_ratio: float = 0.0):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.use_film = use_film
        self.use_bp = use_bp
        self.band_gate = band_gate
        if use_film:
            self.film_q = FiLM(dim)
            self.film_k = FiLM(dim)
            self.film_v = FiLM(dim) if use_film_v else None
        # 双通路：EMA 注意力（凸通路）保留，带通核作为**残差**并行加上，而非替换
        if use_bp and use_ema:
            self.attn = EMAAttention(dim, num_heads, k=ema_k, g=ema_g, qkv_bias=qkv_bias,
                                      attn_drop=attn_drop, proj_drop=drop, conv_enabled=conv_enabled,
                                      dw_conv=dw_conv, se_ratio=se_ratio)
            self.band = GaborBandPath(dim, num_heads)
        elif use_bp:
            self.attn = BandPassSpectralAttention(dim, num_heads, qkv_bias=qkv_bias,
                                                  attn_drop=attn_drop, proj_drop=drop)
        elif use_ema:
            self.attn = EMAAttention(dim, num_heads, k=ema_k, g=ema_g, qkv_bias=qkv_bias,
                                      attn_drop=attn_drop, proj_drop=drop, conv_enabled=conv_enabled,
                                      dw_conv=dw_conv, se_ratio=se_ratio)
        else:
            self.attn = nn.MultiheadAttention(dim, num_heads, dropout=attn_drop,
                                              bias=qkv_bias, batch_first=True)
        self.norm2 = norm_layer(dim)
        self.mlp = Mlp(dim, int(dim * mlp_ratio), drop=drop)

    def forward(self, x: torch.Tensor, phi: torch.Tensor | None = None,
                return_attn: bool = False, omega_hat: torch.Tensor | None = None):
        # 双通路：EMA 注意力（凸通路，可 FiLM 温度调制）+ 带通残差（相位门控）
        if self.use_bp and isinstance(self.attn, EMAAttention):
            h = self.norm1(x)
            if self.use_film and phi is not None:
                phi_d = phi.detach()
                h_q = self.film_q(h, phi_d)
                h_k = self.film_k(h, phi_d)
                h_v = self.film_v(h, phi_d) if self.film_v is not None else h
                out, attn = self.attn._compute(h_q, h_k, h_v)
            else:
                out = self.attn(h)
            band = self.band(h, phi=phi, omega_hat=omega_hat, use_gate=self.band_gate)
            if return_attn:
                self.attn_out = self.attn.last_attn
            x = x + out + band
            x = x + self.mlp(self.norm2(x))
            return x
        if self.use_bp:
            h = self.norm1(x)
            out = self.attn(h, phi=phi, omega_hat=omega_hat,
                            use_gate=self.band_gate)
            if return_attn:
                self.attn_out = self.attn.last_attn
            x = x + out
            x = x + self.mlp(self.norm2(x))
            return x
        if not isinstance(self.attn, EMAAttention):
            h = self.norm1(x)
            y, attn_w = self.attn(h, h, h, need_weights=return_attn, average_attn_weights=True)
            x = x + y
            if return_attn:
                self.attn_out = attn_w.detach()
        else:
            h = self.norm1(x)
            if self.use_film and phi is not None:
                # FiLM 作用于 Q/K（等效于逐帧注意力温度缩放）与 V（值调制）。
                # 与门控一致，相位在此处 stop-gradient：相位只由相位监督训练，
                # 不被主损失通过 FiLM 间接"劫持"。
                phi_d = phi.detach()
                h_q = self.film_q(h, phi_d)
                h_k = self.film_k(h, phi_d)
                h_v = self.film_v(h, phi_d) if self.film_v is not None else h
                out, attn = self.attn._compute(h_q, h_k, h_v)
                if return_attn:
                    self.attn.last_attn = attn.detach()
                x = x + out
            else:
                out = self.attn(h)
                if return_attn:
                    self.attn.last_attn = self.attn.last_attn
                x = x + out
        x = x + self.mlp(self.norm2(x))
        return x


class SpatialETB(nn.Module):
    """空间增强 Transformer 块：对同一帧内的关节序列做自注意力。"""

    def __init__(self, dim: int, num_heads: int = 8, depth: int = 4, mlp_ratio: float = 2.0,
                 drop: float = 0.0, ema_k: float = 0.75, ema_g: float = 1.5,
                 use_ema: bool = True, conv_enabled: bool = True):
        super().__init__()
        self.blocks = nn.ModuleList([
            Block(dim, num_heads, mlp_ratio, drop=drop, ema_k=ema_k, ema_g=ema_g,
                  use_ema=use_ema, conv_enabled=conv_enabled)
            for _ in range(depth)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, J, dim)"""
        B, T, J, D = x.shape
        h = x.reshape(B * T, J, D)
        for blk in self.blocks:
            h = blk(h)
        return h.reshape(B, T, J, D)


class TemporalETB(nn.Module):
    """时间增强 Transformer 块：对同一关节的跨帧轨迹做自注意力。"""

    def __init__(self, dim: int, num_heads: int = 8, depth: int = 4, mlp_ratio: float = 2.0,
                 drop: float = 0.0, ema_k: float = 0.75, ema_g: float = 1.5,
                 use_ema: bool = True, conv_enabled: bool = True, use_film: bool = False):
        super().__init__()
        self.blocks = nn.ModuleList([
            Block(dim, num_heads, mlp_ratio, drop=drop, ema_k=ema_k, ema_g=ema_g,
                  use_ema=use_ema, conv_enabled=conv_enabled, use_film=use_film)
            for _ in range(depth)
        ])

    def forward(self, x: torch.Tensor, phi: torch.Tensor | None = None) -> torch.Tensor:
        """x: (B, T, J, dim)；phi: (B, T, 1)"""
        B, T, J, D = x.shape
        h = x.permute(0, 2, 1, 3).reshape(B * J, T, D)
        p = None if phi is None else phi.unsqueeze(1).expand(B, J, T, 1).reshape(B * J, T, 1)
        for blk in self.blocks:
            h = blk(h, p)
        return h.reshape(B, J, T, D).permute(0, 2, 1, 3)


class CrossEnhancedBlock(nn.Module):
    """C-ETB 交叉增强融合块。

    时间特征出 Q、K，空间特征出 V；注意力输出即"被时间动态滤波的空间特征"，
    最终融合为 H_C = α·X_OS + X_OT。α 可退化为逐帧的 α_t = α·(1+η·φ_t)。
    当 adaptive=True 时，额外支持基于全身运动强度 κ_t 的动态融合。
    """

    def __init__(self, dim: int, num_heads: int = 8, mlp_ratio: float = 2.0, drop: float = 0.0,
                 use_film: bool = False, adaptive: bool = False,
                 scalar_kappa: bool = False, joint_bias: bool = False,
                 num_joints: int = 17, bias_mode: str = "topo",
                 bias_gamma: float = 0.6, bias_scale: float = 0.02):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.use_film = use_film
        self.adaptive = adaptive
        self.scalar_kappa = bool(scalar_kappa)
        self.joint_bias = None
        self.bias_mode = bias_mode
        self.bias_gamma = float(bias_gamma)
        self.bias_scale = float(bias_scale)
        if joint_bias:
            # 骨骼拓扑先验：仅在注意力的 softmax 前加一份 (J, J) 偏置，
            # 参数量 J^2=289，与 dim 无关，是"给轻量模型补归纳偏置"的最小干预。
            # 其它 bias_mode 的语义见 initial_joint_bias 的说明。
            init = initial_joint_bias(bias_mode, num_joints, self.bias_gamma,
                                      self.bias_scale)
            self.joint_bias = nn.Parameter(init)
        if use_film:
            self.film_q = FiLM(dim)
            self.film_k = FiLM(dim)
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(dim, int(dim * mlp_ratio), drop=drop)
        self.alpha = nn.Parameter(torch.tensor(0.5))
        self.eta = nn.Parameter(torch.tensor(0.0))
        if adaptive:
            if self.scalar_kappa:
                # 标量门控：alpha_t = alpha * (1 + eta_kappa * kappa_t)
                # 与相位路径 alpha_t = alpha * (1 + eta * phi_t) 完全同构，
                # 每层只多 1 个参数（原 MLP 版本每层 49 个，196 个参数在
                # 6 个 seed 的配对检验下无显著效果，疑为过拟合）。
                self.eta_kappa = nn.Parameter(torch.tensor(0.0))
            else:
                # 运动强度 -> 融合系数偏移的轻量映射
                self.kappa_proj = nn.Sequential(nn.Linear(1, 16), nn.GELU(), nn.Linear(16, 1))
                nn.init.zeros_(self.kappa_proj[-1].weight)
                nn.init.zeros_(self.kappa_proj[-1].bias)
        self.last_attn: torch.Tensor | None = None

    def forward(self, x_space: torch.Tensor, x_time: torch.Tensor,
                phi: torch.Tensor | None = None, kappa: torch.Tensor | None = None):
        """x_space/x_time: (B, T, J, dim)；phi: (B, T, 1)；kappa: (B, T, 1)"""
        B, T, J, D = x_space.shape
        hq = self.norm_q(x_time)
        hkv = self.norm_kv(x_space)
        phi4 = None if phi is None else phi.unsqueeze(-1)      # (B, T, 1, 1)
        if self.use_film and phi4 is not None:
            phi4 = phi4.detach()      # 与门控/FiLM 一致：相位不被主损失劫持
            hq = self.film_q(hq, phi4)
            hkv_f = self.film_k(hkv, phi4)
        else:
            hkv_f = hkv

        q = self.q_proj(hq).reshape(B, T, J, self.num_heads, self.head_dim).transpose(2, 3)
        k = self.k_proj(hkv_f).reshape(B, T, J, self.num_heads, self.head_dim).transpose(2, 3)
        v = self.v_proj(hkv).reshape(B, T, J, self.num_heads, self.head_dim).transpose(2, 3)
        attn = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if self.joint_bias is not None:
            # (J, J) -> (1, 1, 1, J, J)，对 batch / 帧 / 头广播
            attn = attn + self.joint_bias.to(attn.dtype).view(1, 1, 1, J, J)
        attn = attn.softmax(dim=-1)
        self.last_attn = attn.detach()
        out = (attn @ v).transpose(2, 3).reshape(B, T, J, D)
        x_os = self.out_proj(out)

        alpha = self.alpha
        if phi is not None:
            alpha = alpha * (1.0 + self.eta * phi4)         # (B,T,1,1) -> 广播到 J 与 d_c
        if self.adaptive and kappa is not None:
            kappa4 = kappa.unsqueeze(-1)                     # (B, T, 1, 1)
            if self.scalar_kappa:
                delta = self.eta_kappa * kappa4              # (B, T, 1, 1)
            else:
                delta = self.kappa_proj(kappa4)              # (B, T, 1, 1)
            alpha = alpha * (1.0 + delta)
        h = alpha * x_os + x_time
        h = h + self.mlp(self.norm2(h))
        return h
