"""DDCEFormer 主干与 PABFormer（相位自适应带宽 Transformer）。

架构（依 DDCEFormer 论文正文重写，其官方仓库未公开模型代码）：

  每层 L = 1..depth：
      并行分支：
          S-ETB：对同一帧内的关节序列做自注意力          -> X_S
          T-ETB：对同一关节的跨帧轨迹做自注意力          -> X_T
      C-ETB 交叉增强融合（时间特征出 Q/K，空间特征出 V）：
          X_OS = CrossAttn(Q=X_T, K=X_S, V=X_S)
          H    = alpha*X_OS + X_T
      残差输出送入下一层，逐层精化。

PABFormer = DDCEFormer + 相位自适应带宽调制：
  * 相位推断分支输出逐帧相位 phi_t
  * FiLM 调制时间注意力（及交叉注意力）的 Q/K
    —— 等价于逐帧的注意力温度缩放（Proposition 2）
  * 融合系数逐帧化 alpha_t = alpha*(1+eta*phi_t)
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from .blocks import Block, CrossEnhancedBlock


class _SpatialBlock(nn.Module):
    """帧内关节自注意力（作用在 (B*T, J, D)）。"""

    def __init__(self, dim, num_heads, mlp_ratio, drop, ema_k, ema_g, use_ema, conv_enabled,
                 dw_conv=False, se_ratio=0.0):
        super().__init__()
        self.block = Block(dim, num_heads, mlp_ratio, drop=drop, ema_k=ema_k, ema_g=ema_g,
                           use_ema=use_ema, conv_enabled=conv_enabled,
                           dw_conv=dw_conv, se_ratio=se_ratio)

    def forward(self, h):
        B, T, J, D = h.shape
        x = h.reshape(B * T, J, D)
        x = self.block(x)
        return x.reshape(B, T, J, D)


class _TemporalBlock(nn.Module):
    """跨帧轨迹自注意力（作用在 (B*J, T, D)），支持 FiLM 相位调制。"""

    def __init__(self, dim, num_heads, mlp_ratio, drop, ema_k, ema_g, use_ema,
                 conv_enabled, use_film, use_bp=False, band_gate=True, use_film_v=False,
                 dw_conv=False, se_ratio=0.0):
        super().__init__()
        self.block = Block(dim, num_heads, mlp_ratio, drop=drop, ema_k=ema_k, ema_g=ema_g,
                           use_ema=use_ema, conv_enabled=conv_enabled, use_film=use_film,
                           use_bp=use_bp, band_gate=band_gate, use_film_v=use_film_v,
                           dw_conv=dw_conv, se_ratio=se_ratio)

    def forward(self, h, phi=None, omega_hat=None, kappa=None):
        B, T, J, D = h.shape
        x = h.permute(0, 2, 1, 3).reshape(B * J, T, D)
        p = None
        if phi is not None:
            p = phi.unsqueeze(1).expand(B, J, T, 1).reshape(B * J, T, 1)
        oh = None
        if omega_hat is not None:
            oh = omega_hat.unsqueeze(1).expand(B, J).reshape(B * J)
        x = self.block(x, p, omega_hat=oh)
        return x.reshape(B, J, T, D).permute(0, 2, 1, 3)


class DDCELayer(nn.Module):
    """一层：并行 S-ETB / T-ETB + C-ETB 交叉融合。"""

    def __init__(self, dim, num_heads=8, mlp_ratio=2.0, drop=0.0, ema_k=0.75, ema_g=1.5,
                 use_ema=True, conv_enabled=True, use_film=False, fusion="cross",
                 use_bp=False, band_gate=True, use_film_v=False, dw_conv=False, se_ratio=0.0,
                 adaptive_fusion=False, scalar_kappa=False, joint_bias=False, num_joints=17,
                 bias_mode: str = "topo", bias_gamma: float = 0.6,
                 bias_scale: float = 0.02):
        super().__init__()
        self.fusion = fusion
        self.adaptive_fusion = adaptive_fusion
        self.spatial = _SpatialBlock(dim, num_heads, mlp_ratio, drop, ema_k, ema_g,
                                     use_ema, conv_enabled, dw_conv=dw_conv, se_ratio=se_ratio)
        self.temporal = _TemporalBlock(dim, num_heads, mlp_ratio, drop, ema_k, ema_g,
                                       use_ema, conv_enabled, use_film, use_bp,
                                       band_gate=band_gate, use_film_v=use_film_v,
                                       dw_conv=dw_conv, se_ratio=se_ratio)
        if fusion == "cross":
            self.cross = CrossEnhancedBlock(dim, num_heads=num_heads, mlp_ratio=mlp_ratio,
                                            drop=drop, use_film=use_film,
                                            adaptive=adaptive_fusion,
                                            scalar_kappa=scalar_kappa,
                                            joint_bias=joint_bias,
                                            num_joints=num_joints,
                                            bias_mode=bias_mode,
                                            bias_gamma=bias_gamma,
                                            bias_scale=bias_scale)
        elif fusion == "gated":
            self.gate = nn.Sequential(nn.Linear(2 * dim, dim), nn.Sigmoid())
        self.norm = nn.LayerNorm(dim)

    def forward(self, h, phi=None, omega_hat=None, kappa=None):
        x_s = self.spatial(h)
        x_t = self.temporal(h, phi, omega_hat, kappa=kappa)
        if self.fusion == "cross":
            fused = self.cross(x_s, x_t, phi, kappa)
        elif self.fusion == "gated":
            g = self.gate(torch.cat([x_s, x_t], dim=-1))
            fused = g * x_s + (1 - g) * x_t
        else:
            fused = x_s + x_t
        return self.norm(h + fused)


def kinetic_energy(x: torch.Tensor, eps: float = 1e-6,
                   per_joint: bool = False) -> torch.Tensor:
    """由输入 2D 序列计算运动能量 κ ∈ [0,1]。

    per_joint=False：全身平均强度，形状 (B, T, 1)；
    per_joint=True ：逐关节强度，形状 (B, T, J)——每个关节拥有自己的
                     融合系数，条件化粒度从"片段级"细化到"关节级"。

    动机：远端关节高频误差大，单关节（腕）速度不足以刻画全身运动强度；
    而全身平均又会把远端的高运动量稀释到近端关节的静止上。逐关节版本
    在两者之间取得折中：每个关节按自身位移归一化，互不稀释。
    """
    B, T, J, _ = x.shape
    vel = x[:, 1:] - x[:, :-1]                       # (B, T-1, J, 2)
    ke = vel.norm(dim=-1)                            # (B, T-1, J)
    ke = torch.nn.functional.pad(ke, (0, 0, 1, 0), mode="replicate")   # (B, T, J)
    # 逐片段归一化到 0~1（逐关节或整体共用同一尺度）
    if per_joint:
        ke_max = ke.amax(dim=1, keepdim=True)        # (B, 1, J)
        return ke / (ke_max + eps)                   # (B, T, J)
    ke = ke.mean(dim=-1)                             # (B, T-1)
    ke = ke.unsqueeze(-1)
    ke_max = ke.max(dim=1, keepdim=True)[0]
    return ke / (ke_max + eps)                       # (B, T, 1)


#: 远端关节（内部协议序）：膝 2/5、踝 3/6、肘 12/15、腕 13/16。
#: 动作捕捉中远端关节的 2D 检测误差最大、运动速度最高，是 MPJPE 的主要来源。
DISTAL_JOINTS = (2, 3, 5, 6, 12, 13, 15, 16)


class DistalEnhance(nn.Module):
    """远端关节增强（Distal Enhancement）。

    对远端 8 关节子集施加时间维深度卷积（k=3）+ 逐位置线性变换的残差通路，
    仅作用于远端关节，不改变主干结构；参数量 O(8·d·3 + 8·d²)。
    卷积与线性层均零初始化：训练初期为恒等映射，随训练逐渐学出
    远端关节的时间平滑/增强，避免破坏预训练动态。
    """

    def __init__(self, dim: int, joints: tuple[int, ...] = DISTAL_JOINTS, k: int = 3):
        super().__init__()
        self.register_buffer("idx", torch.tensor(list(joints), dtype=torch.long))
        self.dw = nn.Conv1d(dim, dim, kernel_size=k, padding=k // 2, groups=dim)
        self.pw = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)
        nn.init.zeros_(self.dw.weight)
        nn.init.zeros_(self.dw.bias)
        nn.init.zeros_(self.pw.weight)
        nn.init.zeros_(self.pw.bias)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """h: (B, T, J, D) -> (B, T, J, D)；残差只加在远端关节上。"""
        B, T, J, D = h.shape
        n = self.idx.numel()
        sub = h.index_select(2, self.idx)                          # (B, T, n, D)
        x = sub.permute(0, 2, 3, 1).reshape(B * n, D, T)           # (B·n, D, T)
        x = self.dw(x)                                             # 时间深度卷积
        x = x.reshape(B, n, D, T).permute(0, 3, 1, 2)              # (B, T, n, D)
        x = self.norm(self.pw(x))
        delta = torch.zeros_like(h)
        delta.index_copy_(2, self.idx, x)
        return h + delta


class DDCEFormer(nn.Module):
    """双域交叉增强 Transformer（逐层并行 + 交叉融合）。"""

    def __init__(
        self,
        num_joints: int = 17,
        num_frames: int = 81,
        in_chans: int = 2,
        embed_dim: int = 64,
        depth: int = 4,
        num_heads: int = 8,
        mlp_ratio: float = 2.0,
        drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        ema_k: float = 0.75,
        ema_g: float = 1.5,
        use_ema: bool = True,
        conv_enabled: bool = True,
        fusion: str = "cross",
        use_film: bool = False,
        use_bp: bool = False,
        band_gate: bool = True,
        freq_match: bool = True,
        use_film_v: bool = False,
        dw_conv: bool = False,
        se_ratio: float = 0.0,
        temporal_dim_ratio: int | None = None,   # 兼容旧参数；本实现时间与空间同维
        adaptive_fusion: bool = False,
        distal_enhance: bool = False,
        # 消融开关：训练脚本对**所有**模型统一传入，本类只需接受（不能报
        # unexpected keyword argument，曾使 ddceformer_e60_s2 一启动就失败）。
        # no_adaptive 的语义与 adaptive_fusion 等价（关闭 κ 驱动调制）。
        no_adaptive: bool = False,
        const_kappa: bool = False,
        per_joint_kappa: bool = False,
        scalar_kappa: bool = False,
        joint_bias: bool = False,
        bias_mode: str = "topo",
        bias_gamma: float = 0.6,
        bias_scale: float = 0.02,
        vel_input: bool = False,
    ):
        super().__init__()
        assert fusion in ("cross", "concat", "gated")
        self.use_bp = use_bp
        self.band_gate = band_gate
        self.freq_match = freq_match
        self.num_joints = num_joints
        self.num_frames = num_frames
        self.fusion = fusion
        self.use_film = use_film
        self.adaptive_fusion = bool(adaptive_fusion) and not bool(no_adaptive)
        # 本类不实现逐关节 κ / 常数 κ，仅记录传入值以便日志核查
        self.const_kappa = bool(const_kappa)
        self.per_joint_kappa = bool(per_joint_kappa)
        self.scalar_kappa = bool(scalar_kappa)
        self.joint_bias = bool(joint_bias)
        self.bias_mode = bias_mode
        self.bias_gamma = float(bias_gamma)
        self.bias_scale = float(bias_scale)
        self.vel_input = bool(vel_input)

        d = embed_dim
        # 速度通道：把 (dx, dy) 拼进输入，等价于给模型显式的运动信息，
        # 用于替代已证无效的手工运动能量 κ 门控。参数量仅 +2d。
        self.embed = nn.Linear(in_chans + (2 if self.vel_input else 0), d)
        self.pos_spatial = nn.Parameter(torch.zeros(1, 1, num_joints, d))
        self.pos_temporal = nn.Parameter(torch.zeros(1, num_frames, 1, d))
        nn.init.normal_(self.pos_spatial, std=0.02)
        nn.init.normal_(self.pos_temporal, std=0.02)
        self.distal = DistalEnhance(d) if distal_enhance else None

        self.layers = nn.ModuleList([
            DDCELayer(d, num_heads=num_heads, mlp_ratio=mlp_ratio, drop=drop_rate,
                      ema_k=ema_k, ema_g=ema_g, use_ema=use_ema, conv_enabled=conv_enabled,
                      use_film=use_film, fusion=fusion, use_bp=use_bp,
                      band_gate=band_gate, use_film_v=use_film_v,
                      dw_conv=dw_conv, se_ratio=se_ratio,
                      adaptive_fusion=adaptive_fusion,
                      scalar_kappa=scalar_kappa, joint_bias=joint_bias,
                      num_joints=num_joints, bias_mode=bias_mode,
                      bias_gamma=bias_gamma, bias_scale=bias_scale)
            for _ in range(depth)
        ])
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 3))
        self.phase_head = None

    def _prep_input(self, x: torch.Tensor) -> torch.Tensor:
        """可选的速度通道拼接：x (B,T,J,2) -> (B,T,J,4) = [x, dx]，首帧复用第二帧差分。"""
        if not getattr(self, "vel_input", False):
            return x
        vel = torch.zeros_like(x)
        if x.shape[1] > 1:
            vel[:, 1:] = x[:, 1:] - x[:, :-1]
            vel[:, 0] = vel[:, 1]
        return torch.cat([x, vel], dim=-1)

    def forward(self, x: torch.Tensor, return_phase: bool = False, phi_override=None):
        """基线主干：x: (B, T, J, 2) -> (B, T, J, 3)。不带任何相位条件化。"""
        B, T, J, _ = x.shape
        h = self.embed(self._prep_input(x)) + self.pos_spatial[:, :, :J] + self.pos_temporal[:, :T]
        if self.distal is not None:
            h = self.distal(h)
        for layer in self.layers:
            h = layer(h, None, None)
        out = self.head(h)
        if return_phase:
            return out, None
        return out


class PABFormer(DDCEFormer):
    """相位自适应带宽 Transformer：在 DDCEFormer 上加入相位条件化。"""

    def __init__(self, *args, phase_hidden: int = 64, **kwargs):
        kwargs.setdefault("use_film", True)
        self.phase_tau = float(kwargs.pop('phase_tau', 6.0))
        super().__init__(*args, **kwargs)
        self.phase_mlp = nn.Sequential(
            nn.Linear(2, phase_hidden), nn.GELU(),
            nn.Linear(phase_hidden, phase_hidden), nn.GELU(),
            nn.Linear(phase_hidden, 1),
        )
        self.phase_head = _PhaseInfer(self.phase_mlp)

    def phase_variable(self, x: torch.Tensor) -> torch.Tensor:
        """门控实际使用的相位变量（确定性，定义 2），形状 (B, T, 1)。"""
        return deterministic_phase(x, tau=self.phase_tau)

    def forward(self, x: torch.Tensor, return_phase: bool = False, phi_override=None):
        """相位自适应版本：门控由确定性相位驱动，学到的相位头仅作辅助预测。"""
        B, T, J, _ = x.shape
        phi_pred = self.phase_head(x) if self.phase_head is not None else None
        phi = deterministic_phase(x, tau=self.phase_tau)
        if phi_override is not None:          # 机理实验：强制 φ=0 / 1
            phi = phi_override.to(phi.dtype)
        omega_hat = None
        if self.use_bp and self.phase_head is not None and self.freq_match:
            omega_hat = self.phase_head.frequency_estimate(x)
        h = self.embed(self._prep_input(x)) + self.pos_spatial[:, :, :J] + self.pos_temporal[:, :T]
        for layer in self.layers:
            h = layer(h, phi, omega_hat)
        out = self.head(h)
        if return_phase:
            # 返回**学到的辅助预测**（相位损失监督它）；门控用的是上面的确定性相位
            return out, (phi_pred if phi_pred is not None else phi)
        return out


def deterministic_phase(x: torch.Tensor, tau: float = 6.0) -> torch.Tensor:
    """由腕关节速度峰值构造的**确定性**相位变量 φ_t ∈ (0,1)，形状 (B, T, 1)。

    定义 2：φ_t = exp(-((t - t̂)/τ)^2)，t̂ 为腕速峰值帧。

    为什么门控用确定性相位而不是学出来的头：
      (1) 相位头的感受野只有几帧，**无法在整段窗口内定位全局峰值**，因此会收敛到
          常数（实测相位恒为 1 或恒为 ~0.6），门控随之退化为常数，"相位自适应"失效；
      (2) 即便改成能定位峰值的主损失仍会通过门控**劫持**相位（把 φ 推向常数 1）；
      (3) 相位的语义必须是"何时是爆发帧"。论文 §4.5 已把相位的最终来源交给
          可编辑的知识原生决策层，训练时用确定性定义式与之一致，部署时由决策层
          替换（§5.5 的事件帧定位实验正是这一替换的量化）。
    学出来的相位头保留为**辅助预测头**：它回答"该相位能否仅由观测预测"，用于 §5.2 的
    可预测性分析；它不参与门控，因此不会发生相位劫持。
    """
    from src.models.loss import pseudo_phase, wrist_speed_from_2d
    ws = wrist_speed_from_2d(x)                     # (B, T)
    return pseudo_phase(ws, tau=tau).unsqueeze(-1)  # (B, T, 1)


class _PhaseInfer(nn.Module):
    """由原始 2D 序列推断逐帧相位的轻量分支。

    以腕关节速度曲线为输入，经一维卷积提取局部动态，输出 sigmoid 相位。
    训练时用腕速峰值构造的伪相位做监督（可替换为 Jev 决策层给出的标注）。
    """

    def __init__(self, mlp: nn.Module):
        super().__init__()
        self.mlp = mlp
        self.conv = nn.Sequential(
            nn.Conv1d(2, 32, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(32, 32, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.out = nn.Linear(32, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, J, 2) -> (B, T, 1)"""
        B, T, J, _ = x.shape
        wrist = x[:, :, [13, 16], :]           # 协议序：13=wri_L, 16=wri_R
        d = wrist[:, 1:, :, :] - wrist[:, :-1, :, :]
        vel = torch.stack([d[..., 0].abs().mean(dim=-1), d[..., 1].abs().mean(dim=-1)], dim=1)
        vel = torch.nn.functional.pad(vel, (1, 0))
        h = self.conv(vel).permute(0, 2, 1)
        return torch.sigmoid(self.out(h))

    def frequency_estimate(self, x: torch.Tensor) -> torch.Tensor:
        """从腕关节速度谱估计片段级主频（归一化到 0~1）。

        做法：对去均值的腕速序列做实 FFT，取除直流外能量最大的频率分量。
        该估计是输入的确定性统计量（不引入可学习参数），用于把 Gabor 核的中心频率
        匹配到片段的实际运动频率（matched filtering）。
        """
        B, T, J, _ = x.shape
        wrist = x[:, :, [13, 16], :]           # 协议序：13=wri_L, 16=wri_R
        d = wrist[:, 1:, :, :] - wrist[:, :-1, :, :]
        vel = d.norm(dim=-1).mean(-1).float()            # (B, T-1)
        vel = vel - vel.mean(dim=1, keepdim=True)
        n = vel.shape[1]
        nfft = 1
        while nfft < n:
            nfft *= 2
        spec = torch.fft.rfft(vel, n=nfft, dim=1).abs()
        spec[:, 0] = 0.0
        freqs = torch.fft.rfftfreq(nfft, d=1.0).to(vel.device) * (2 * math.pi)
        idx = spec.argmax(dim=1)
        omega = freqs[idx].clamp(0.0, math.pi)
        return (omega / math.pi).clamp(0.0, 1.0)


class MASTFormer(DDCEFormer):
    """MASTFormer: Motion-Adaptive Spatio-Temporal Transformer.

    核心创新（区别于 DDCEFormer / PABFormer）：
      1. 全身运动能量门控 (Kinetic Gate)：综合所有关节速度构造运动强度 κ_t，
         比单关节（腕）速度更能刻画全身运动爆发。
      2. 自适应时空融合 (Adaptive Fusion)：交叉融合系数 α 随 κ_t 动态变化，
         高运动强度时自动增强时间分支权重。
      3. 保留 EMA 注意力 + 卷积局部通路，不引入 Band-Pass（审稿人已指出其 ℓ₂ 增益问题）。
    """

    def __init__(self, *args, no_adaptive: bool = False, const_kappa: bool = False,
                 per_joint_kappa: bool = False, **kwargs):
        # 消融开关：
        #   no_adaptive  —— 关闭式 (4) 的 κ 驱动调制（α_t 退化为常数 α），用于分离结构贡献
        #   const_kappa  —— 将 κ_t 固定为常数 0.5，用于排除"仅多了少量参数"的解释
        #   per_joint_kappa —— 逐关节 κ（α_{t,j}），而非全身共享的 α_t
        kwargs.setdefault("adaptive_fusion", not no_adaptive)
        kwargs.setdefault("use_film", False)
        kwargs.setdefault("use_bp", False)
        kwargs.setdefault("use_ema", True)
        kwargs.setdefault("conv_enabled", True)
        super().__init__(*args, **kwargs)
        self.const_kappa = bool(const_kappa)
        self.per_joint_kappa = bool(per_joint_kappa)

    def forward(self, x: torch.Tensor, return_phase: bool = False, phi_override=None):
        """MASTFormer 前向：用运动能量 κ 驱动自适应融合。"""
        B, T, J, _ = x.shape
        kappa = kinetic_energy(x, per_joint=self.per_joint_kappa)   # (B,T,1) 或 (B,T,J)
        if self.const_kappa:
            kappa = torch.full_like(kappa, 0.5)
        h = self.embed(self._prep_input(x)) + self.pos_spatial[:, :, :J] + self.pos_temporal[:, :T]
        if self.distal is not None:
            h = self.distal(h)
        for layer in self.layers:
            h = layer(h, phi=None, omega_hat=None, kappa=kappa)
        out = self.head(h)
        if return_phase:
            return out, None
        return out


class AnchorHead(nn.Module):
    """Jev 知识监督的锚点定位头：输出窗口内"每一帧为冲击锚点"的 logits。

    与 ``_PhaseInfer`` 的关键区别：
      * ``_PhaseInfer`` 逐帧回归 φ，卷积感受野只有几帧，无法在整段窗口内定位全局
        峰值，实测会塌缩为常数（见 deterministic_phase 的注释）。
      * 本头把"定位"写成 (B, T) 上的**分类**问题 —— 哪一帧是锚点；再用轻量全窗口
        自注意力聚合全局信息，最后取 softmax 的期望得到亚帧精度的锚点位置。

    训练时由 Jev 决策层给出的锚点帧做交叉熵监督（见 scripts/jev_anchor_labeling.py）；
    推理时不调用 Jev，直接 argmax/期望，因此不增加任何推理延迟。
    """

    def __init__(self, num_frames: int, hidden: int = 48, num_heads: int = 2):
        super().__init__()
        self.num_frames = num_frames
        # 膨胀深度卷积替代全窗口自注意力：感受野 5+2+8+32+64 = 111 帧 > T，
        # 足以让每一帧看到整段窗口，但省掉 attention 的 kernel 开销
        # （实测 attention 版推理 FPS 从 52 掉到 37，卷积版回到同一量级）
        self.conv = nn.Sequential(
            nn.Conv1d(4, hidden, 5, padding=2), nn.GELU(),
            nn.Conv1d(hidden, hidden, 3, padding=16, dilation=16, groups=hidden), nn.GELU(),
            nn.Conv1d(hidden, hidden, 3, padding=32, dilation=32, groups=hidden), nn.GELU(),
            nn.Conv1d(hidden, hidden, 1),
        )
        self.norm = nn.LayerNorm(hidden)
        self.out = nn.Linear(hidden, 1)
        # 零初始化输出：训练初期 logits 恒为 0 → 均匀分布 → 锚点在窗口中心，
        # 与"无先验"的初始状态一致，不会破坏主干既有动态
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.register_buffer("frame_idx", torch.arange(num_frames).float(), persistent=False)

    @staticmethod
    def _signals(x: torch.Tensor) -> torch.Tensor:
        """(B,T,J,2) -> (B,4,T)：左右腕速 + 全身运动能量 + 加速度幅值。"""
        T = x.shape[1]
        wrist = x[:, :, [13, 16], :]                       # 协议序 13=wri_L, 16=wri_R
        d = wrist[:, 1:] - wrist[:, :-1]                   # (B,T-1,2,2)
        v = d.norm(dim=-1).mean(dim=-1)                    # (B,T-1)
        v = torch.nn.functional.pad(v, (1, 0))             # (B,T)
        v = v / (v.amax(dim=1, keepdim=True) + 1e-6)
        acc = torch.nn.functional.pad((v[:, 1:] - v[:, :-1]).abs(), (1, 0))
        acc = acc / (acc.amax(dim=1, keepdim=True) + 1e-6)
        ke = kinetic_energy(x).squeeze(-1)                 # (B,T)
        return torch.stack([v, ke, acc, v * ke], dim=1)    # (B,4,T)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv(self._signals(x)).permute(0, 2, 1)   # (B,T,H)
        h = self.norm(h)
        return self.out(h).squeeze(-1)                     # (B,T)

    def phase(self, logits: torch.Tensor, tau: float) -> tuple[torch.Tensor, torch.Tensor]:
        """logits -> (φ, 锚点位置)。φ_t = exp(-((t-â)/τ)²)，与定义 2 同尺度。"""
        t = self.frame_idx[: logits.shape[1]].to(logits.dtype)
        p = logits.softmax(dim=-1)
        a = (p * t).sum(dim=-1)                            # (B,) 期望锚点（亚帧精度）
        phi = torch.exp(-(((t.unsqueeze(0) - a.unsqueeze(1)) / tau) ** 2)).unsqueeze(-1)
        return phi, a


class JAPAFormer(MASTFormer):
    """Jev-Anchored Phase-Aware Transformer（新模型候选）。

    在 MASTFormer（κ 运动能量驱动的自适应时空融合）之上加一条**锚点条件化**通路：

      1. ``AnchorHead`` 用 Jev 决策层标注的冲击/关键帧做监督，学出"哪一帧是锚点"；
      2. 由锚点构造相位 φ_t = exp(-((t-â)/τ)²)，作为 FiLM 条件调制时间注意力，
         与 MASTFormer 的 κ 门控并行 —— 前者刻画"何时"，后者刻画"多剧烈"；
      3. 推理时锚点由本模型自己预测，**不调用 Jev**，推理延迟与 MASTFormer 同级。

    这样 Jev 的价值体现在训练期知识注入（它定位锚点的误差 2.66 帧，启发式 21.88 帧），
    而效率维度（FPS / 显存 / 参数量）不被决策层调用拖累。
    """

    def __init__(self, *args, anchor_tau: float = 6.0, anchor_hidden: int = 48,
                 phase_gate: bool = True, **kwargs):
        # phase_gate=True：相位走 FiLM 门控（精度优先，但实测 FPS 52→36）；
        # phase_gate=False：锚点头只做辅助监督 + 难例加权，推理结构与 MASTFormer 完全一致
        kwargs.setdefault("use_film", bool(phase_gate))
        self.anchor_tau = float(anchor_tau)
        self.phase_gate = bool(phase_gate)
        super().__init__(*args, **kwargs)
        self.anchor_head = AnchorHead(self.num_frames, anchor_hidden)
        self.last_anchor_logits: torch.Tensor | None = None
        self.last_anchor_pos: torch.Tensor | None = None

    def forward(self, x: torch.Tensor, return_phase: bool = False, phi_override=None):
        B, T, J, _ = x.shape
        kappa = kinetic_energy(x, per_joint=self.per_joint_kappa)   # (B,T,1) 或 (B,T,J)
        if self.const_kappa:
            kappa = torch.full_like(kappa, 0.5)
        logits = self.anchor_head(x)
        phi, anchor = self.anchor_head.phase(logits, self.anchor_tau)
        if phi_override is not None:
            phi = phi_override.to(phi.dtype)
        self.last_anchor_logits = logits
        self.last_anchor_pos = anchor
        phi_in = phi if self.phase_gate else None
        h = self.embed(self._prep_input(x)) + self.pos_spatial[:, :, :J] + self.pos_temporal[:, :T]
        if self.distal is not None:
            h = self.distal(h)
        for layer in self.layers:
            h = layer(h, phi_in, None, kappa=kappa)
        out = self.head(h)
        if return_phase:
            return out, phi
        return out


class _SMKTemporal(nn.Module):
    """SMK 时间块包装：把 (B,T,J,D) 展平为 (B·J,T,D) 交给谱混合核。"""

    def __init__(self, dim, num_heads=2, mlp_ratio=2.0, drop=0.0, use_light_attn=True):
        super().__init__()
        from .smk import SMKBlock
        self.block = SMKBlock(dim, num_heads, mlp_ratio, drop, use_light_attn)

    def forward(self, h, phi=None, omega_hat=None, kappa=None):
        B, T, J, D = h.shape
        x = h.permute(0, 2, 1, 3).reshape(B * J, T, D)
        k = None
        if kappa is not None:
            if kappa.shape[-1] == 1:                      # 全身共享 κ_t
                k = kappa.unsqueeze(1).expand(B, J, T, 1).reshape(B * J, T, 1)
            else:                                          # 逐关节 κ_{t,j}
                k = kappa.permute(0, 2, 1).reshape(B * J, T, 1)
        x = self.block(x, k)
        return x.reshape(B, J, T, D).permute(0, 2, 1, 3)


class SMKFormer(DDCEFormer):
    """SMKFormer：以谱混合核替换时间注意力。

    与 MASTFormer 的区别：
      MASTFormer 在原有 EMA 时间注意力之上加一个融合系数调制（该支路实测坍缩为
      常数）；SMKFormer 直接把时间流的**算子**换成一组成员滤波器，混合权重由 κ
      调度，因此时间流的频率响应可解析、可画图、可做误差功率谱归因。
    """

    def __init__(self, *args, per_joint_kappa: bool = False,
                 use_light_attn: bool = True,
                 no_adaptive: bool = False, const_kappa: bool = False, **kwargs):
        # no_adaptive / const_kappa 由训练脚本统一传入；SMK 不经过 α 调制支路，直接忽略
        kwargs.setdefault("use_film", False)
        kwargs.setdefault("use_bp", False)
        kwargs.setdefault("use_ema", True)
        kwargs.setdefault("conv_enabled", True)
        super().__init__(*args, **kwargs)
        self.per_joint_kappa = bool(per_joint_kappa)
        dim = int(self.layers[0].norm.normalized_shape[0])
        for layer in self.layers:
            layer.temporal = _SMKTemporal(dim, 2, 2.0, use_light_attn=use_light_attn)

    def forward(self, x: torch.Tensor, return_phase: bool = False, phi_override=None):
        B, T, J, _ = x.shape
        kappa = kinetic_energy(x, per_joint=self.per_joint_kappa)
        h = self.embed(self._prep_input(x)) + self.pos_spatial[:, :, :J] + self.pos_temporal[:, :T]
        if self.distal is not None:
            h = self.distal(h)
        for layer in self.layers:
            h = layer(h, phi=None, omega_hat=None, kappa=kappa)
        out = self.head(h)
        if return_phase:
            return out, None
        return out


class MixSTEBackbone(nn.Module):
    """MixSTE 官方实现的封装（作为同流水线基线）。

    接口统一为 (B, T, J, 2) -> (B, T, J, 3)，输出单位为米。
    """

    def __init__(self, num_frames: int = 81, num_joints: int = 17, embed_dim_ratio: int = 32,
                 depth: int = 4, num_heads: int = 8, mlp_ratio: float = 2.0):
        super().__init__()
        from .mixste_ref import MixSTE_seperate
        self.net = MixSTE_seperate(num_frame=num_frames, num_joints=num_joints, in_chans=2,
                                   embed_dim_ratio=embed_dim_ratio, depth=depth,
                                   num_heads=num_heads, mlp_ratio=mlp_ratio)

    def phase_variable(self, x: torch.Tensor) -> torch.Tensor:
        """门控实际使用的相位变量（确定性，定义 2），形状 (B, T, 1)。"""
        return deterministic_phase(x, tau=self.phase_tau)

    def forward(self, x: torch.Tensor, return_phase: bool = False, phi_override=None):
        out = self.net(x)
        if return_phase:
            return out, None
        return out


def build_model(name: str, num_frames: int = 81, **kwargs) -> nn.Module:
    """模型工厂。"""
    name = name.lower()
    # 训练脚本统一传入的消融开关：只有 MASTFormer / SMKFormer 消费，
    # 其余模型分支必须丢弃，否则会触发 unexpected keyword argument。
    _no_adapt = bool(kwargs.pop("no_adaptive", False))
    _const_k = bool(kwargs.pop("const_kappa", False))
    _per_joint = bool(kwargs.pop("per_joint_kappa", False))
    # 结构探索开关（默认全关，保证历史 run 可复现）：
    #   scalar_kappa —— κ 门控退化为标量 eta（替代每层 49 参数的 MLP）
    #   joint_bias   —— 骨骼拓扑先验偏置（每层 289 参数）
    #   vel_input    —— 输入拼 (dx,dy) 速度通道（每层 embed +2d，共享一份）
    _scalar_k = bool(kwargs.pop("scalar_kappa", False))
    _jbias = bool(kwargs.pop("joint_bias", False))
    _vel = bool(kwargs.pop("vel_input", False))
    _bias_mode = str(kwargs.pop("bias_mode", "topo"))
    # γ：骨骼跳数偏置的衰减率。inf=hard-mask 极限。默认 0.6 保持历史 run 可复现。
    _bias_gamma = float(kwargs.pop("bias_gamma", 0.6))
    # zero/randn 模式使用的随机初始化幅度（仅 randn 生效）
    _bias_scale = float(kwargs.pop("bias_scale", 0.02))
    if name in ("ddceformer_lite", "baseline_lite"):
        # 高效基线：深度可分离卷积 + SE，目标"精度更好、参数更少"
        kwargs.pop("phase_tau", None)
        kwargs.pop("use_film", None)
        kwargs["dw_conv"] = True
        kwargs["se_ratio"] = 4.0
        return DDCEFormer(num_frames=num_frames, **kwargs)
    if name in ("ddceformer", "baseline_ddce"):
        # 基线不使用相位变量：丢弃相位相关参数，避免把基线污染成相位条件化模型
        kwargs.pop("phase_tau", None)
        kwargs.pop("use_film", None)
        kwargs["no_adaptive"] = _no_adapt
        kwargs["scalar_kappa"] = _scalar_k
        kwargs["joint_bias"] = _jbias
        kwargs["bias_mode"] = _bias_mode
        kwargs["bias_gamma"] = _bias_gamma
        kwargs["bias_scale"] = _bias_scale
        kwargs["vel_input"] = _vel
        return DDCEFormer(num_frames=num_frames, **kwargs)
    if name in ("pabformer", "ours"):
        return PABFormer(num_frames=num_frames, **kwargs)
    if name in ("pabformer_bp", "ours_bp"):
        kwargs["use_bp"] = True
        kwargs["use_film"] = False
        kwargs["use_ema"] = False      # 保持旧语义：BPSA 替换时间流 EMA（论文主方法已发布的结果）
        return PABFormer(num_frames=num_frames, **kwargs)
    if name in ("pabformer_bpfilm", "ours_bpfilm"):
        kwargs["use_bp"] = True
        kwargs["use_film"] = True
        return PABFormer(num_frames=num_frames, **kwargs)
    if name in ("pabformer_dual", "ours_dual"):
        # 真正的双通路：EMA 注意力保留（凸通路），Gabor 带通作为残差并行加上（带通路）
        kwargs["use_bp"] = True
        kwargs["use_film"] = True
        kwargs["use_ema"] = True
        kwargs["conv_enabled"] = True
        return PABFormer(num_frames=num_frames, **kwargs)
    if name in ("pabformer_vfilm", "ours_vfilm"):
        # 更丰富的相位条件化：FiLM 同时调制 Q/K/V（不再只用 Q/K）
        kwargs["use_film"] = True
        kwargs["use_film_v"] = True
        kwargs["use_bp"] = False
        kwargs["use_ema"] = True
        return PABFormer(num_frames=num_frames, **kwargs)
    if name in ("pabformer_dualv", "ours_dualv"):
        # 双通路 + FiLM Q/K/V
        kwargs["use_bp"] = True
        kwargs["use_film"] = True
        kwargs["use_film_v"] = True
        kwargs["use_ema"] = True
        kwargs["conv_enabled"] = True
        return PABFormer(num_frames=num_frames, **kwargs)
    if name in ("mastformer", "ours_mast", "mast"):
        # MASTFormer: Motion-Adaptive Spatio-Temporal Transformer
        # 全身运动能量门控 + 自适应时空融合，无 Band-Pass
        kwargs.pop("phase_tau", None)
        kwargs.pop("use_film", None)
        kwargs["no_adaptive"] = _no_adapt
        kwargs["const_kappa"] = _const_k
        kwargs["per_joint_kappa"] = _per_joint
        kwargs["scalar_kappa"] = _scalar_k
        kwargs["joint_bias"] = _jbias
        kwargs["vel_input"] = _vel
        kwargs["bias_mode"] = _bias_mode
        kwargs["bias_gamma"] = _bias_gamma
        kwargs["bias_scale"] = _bias_scale
        return MASTFormer(num_frames=num_frames, **kwargs)
    if name in ("japaformer", "ours_japa"):
        # Jev-Anchored Phase-Aware：锚点由 Jev 标注监督，推理零额外调用
        kwargs.pop("phase_tau", None)
        kwargs.pop("use_film", None)
        kwargs["no_adaptive"] = _no_adapt
        kwargs["const_kappa"] = _const_k
        kwargs["per_joint_kappa"] = _per_joint
        kwargs["scalar_kappa"] = _scalar_k
        kwargs["joint_bias"] = _jbias
        kwargs["vel_input"] = _vel
        kwargs["phase_gate"] = True
        return JAPAFormer(num_frames=num_frames, **kwargs)
    if name in ("japaformer_e", "ours_japa_e"):
        # 效率优先变体：锚点头只做训练期监督，推理图与 MASTFormer 一致
        kwargs.pop("phase_tau", None)
        kwargs.pop("use_film", None)
        kwargs["no_adaptive"] = _no_adapt
        kwargs["const_kappa"] = _const_k
        kwargs["per_joint_kappa"] = _per_joint
        kwargs["scalar_kappa"] = _scalar_k
        kwargs["joint_bias"] = _jbias
        kwargs["vel_input"] = _vel
        kwargs["phase_gate"] = False
        return JAPAFormer(num_frames=num_frames, **kwargs)
    if name in ("smkformer", "ours_smk"):
        # SMKFormer: 谱混合核替换时间流
        kwargs.pop("phase_tau", None)
        kwargs.pop("use_film", None)
        kwargs["per_joint_kappa"] = _per_joint
        return SMKFormer(num_frames=num_frames, **kwargs)
    if name in ("mastformer_de", "ours_mast_de"):
        # MASTFormer + Distal Enhancement（远端关节增强）
        kwargs.pop("phase_tau", None)
        kwargs.pop("use_film", None)
        kwargs["distal_enhance"] = True
        return MASTFormer(num_frames=num_frames, **kwargs)
    if name == "mixste":
        kwargs.pop("phase_tau", None)
        kwargs.pop("use_film", None)
        kwargs.pop("fusion", None)
        kwargs.pop("ema_k", None)
        kwargs.pop("ema_g", None)
        kwargs.pop("use_ema", None)
        kwargs.pop("conv_enabled", None)
        kwargs.pop("temporal_dim_ratio", None)
        return MixSTEBackbone(num_frames=num_frames,
                              embed_dim_ratio=kwargs.get("embed_dim", 32),
                              depth=kwargs.get("depth", 4),
                              num_heads=kwargs.get("num_heads", 8))
    raise ValueError(f"未知模型: {name}")
