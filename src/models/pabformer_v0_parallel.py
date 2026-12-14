"""DDCEFormer 主干与 PABFormer（相位自适应带宽 Transformer）。

DDCEFormer（Yang et al., Neurocomputing 2026, 681:133333）的结构骨架：
  * EMA 注意力（Q/K 压缩至 k·d_m、V 扩张至 g·d_m，并行 3×3 卷积局部通路）
  * 空间增强块 S-ETB 与时间增强块 T-ETB **并行**
  * C-ETB 交叉增强融合：时间特征出 Q/K、空间特征出 V，H_C = α·X_OS + X_OT

PABFormer = DDCEFormer + 相位自适应带宽调制：
  * 相位推断分支输出逐帧相位 φ_t
  * FiLM 调制注意力 Q/K（等价于逐帧温度缩放，见 Proposition 2）
  * 融合系数逐帧化 α_t = α·(1+η·φ_t)

原仓库未公开模型代码（third_party/DDCEFormer/model/ 为空），本实现依据论文正文
重写，作为基线复现与新方法的共同载体。
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .blocks import CrossEnhancedBlock, SpatialETB, TemporalETB


class DDCEFormer(nn.Module):
    """双域交叉增强 Transformer 主干。"""

    def __init__(
        self,
        num_joints: int = 17,
        num_frames: int = 81,
        in_chans: int = 2,
        embed_dim_ratio: int = 32,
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
        temporal_dim_ratio: int = 16,
    ):
        super().__init__()
        assert fusion in ("cross", "concat", "gated")
        self.num_joints = num_joints
        self.num_frames = num_frames
        self.fusion = fusion
        self.use_film = use_film

        d_s = embed_dim_ratio
        d_t = num_joints * temporal_dim_ratio   # 时间分支逐关节维度
        d_t = max(num_heads, (d_t // num_heads) * num_heads)  # 需被头数整除
        d_c = embed_dim_ratio * 4               # 融合公共维度

        self.spatial_embed = nn.Linear(in_chans, d_s)
        self.spatial_pos = nn.Parameter(torch.zeros(1, 1, num_joints, d_s))
        self.temporal_embed = nn.Linear(in_chans, d_t)
        self.temporal_pos = nn.Parameter(torch.zeros(1, num_frames, 1, d_t))
        nn.init.normal_(self.spatial_pos, std=0.02)
        nn.init.normal_(self.temporal_pos, std=0.02)

        self.spatial_etb = SpatialETB(d_s, num_heads=num_heads, depth=depth, mlp_ratio=mlp_ratio,
                                      drop=drop_rate, ema_k=ema_k, ema_g=ema_g,
                                      use_ema=use_ema, conv_enabled=conv_enabled)
        self.temporal_etb = TemporalETB(d_t, num_heads=num_heads, depth=depth, mlp_ratio=mlp_ratio,
                                        drop=drop_rate, ema_k=ema_k, ema_g=ema_g,
                                        use_ema=use_ema, conv_enabled=conv_enabled,
                                        use_film=use_film)

        self.proj_space = nn.Linear(d_s, d_c)
        self.proj_time = nn.Linear(d_t, d_c)
        self.norm_c = nn.LayerNorm(d_c)
        if fusion == "cross":
            self.cross = CrossEnhancedBlock(d_c, num_heads=num_heads, mlp_ratio=mlp_ratio,
                                            drop=drop_rate, use_film=use_film)
        elif fusion == "gated":
            self.gate = nn.Sequential(nn.Linear(2 * d_c, d_c), nn.Sigmoid())
        self.head = nn.Sequential(nn.LayerNorm(d_c), nn.Linear(d_c, 3))

        self.phi_head = None      # PABFormer 中挂载

    # ------------------------------------------------------------------ #
    def infer_phase(self, temporal_feat: torch.Tensor) -> torch.Tensor:
        """从时间分支特征推断逐帧相位 φ ∈ (0,1)，形状 (B, T, 1)。"""
        pooled = temporal_feat.mean(dim=2)                     # (B, T, d_t)
        logits = self.phase_mlp(pooled).squeeze(-1)             # (B, T)
        return torch.sigmoid(logits).unsqueeze(-1)

    def forward(self, x: torch.Tensor, return_phase: bool = False, phi_override=None):
        """x: (B, T, J, 2) -> (B, T, J, 3)

        phi_override: 可选的逐帧相位 (B, T, 1)，用于机理实验中人为设定带宽状态。
        """
        B, T, J, _ = x.shape
        phi = None
        if self.phi_head is not None:
            # 相位需在时间分支之前就可用：先用轻量前向从原始 2D 推断
            phi = self.phi_head(x)                              # (B, T, 1)
            if phi_override is not None:
                phi = phi_override.to(phi.dtype)

        # 空间分支
        hs = self.spatial_embed(x) + self.spatial_pos[:, :, :J]
        hs = self.spatial_etb(hs)                               # (B, T, J, d_s)

        # 时间分支
        ht = self.temporal_embed(x) + self.temporal_pos[:, :T]
        ht = self.temporal_etb(ht, phi)                         # (B, T, J, d_t)

        x_os = self.proj_space(hs)
        x_ot = self.proj_time(ht)

        if self.fusion == "cross":
            h = self.cross(x_os, x_ot, phi)
        elif self.fusion == "concat":
            h = self.norm_c(x_os + x_ot)
        else:  # gated
            g = self.gate(torch.cat([x_os, x_ot], dim=-1))
            h = self.norm_c(g * x_os + (1 - g) * x_ot)

        out = self.head(h)
        if return_phase:
            return out, phi
        return out


class PABFormer(DDCEFormer):
    """相位自适应带宽 Transformer。"""

    def __init__(self, *args, phase_hidden: int = 64, phase_layers: int = 2, **kwargs):
        kwargs.setdefault("use_film", True)
        super().__init__(*args, **kwargs)
        d_s = self.spatial_embed.out_features
        self.phase_mlp = nn.Sequential(
            nn.Linear(2, phase_hidden), nn.GELU(),
            nn.Linear(phase_hidden, phase_hidden), nn.GELU(),
            nn.Linear(phase_hidden, 1),
        )
        self.phi_head = _PhaseInfer(self.phase_mlp)


class _PhaseInfer(nn.Module):
    """由原始 2D 序列推断逐帧相位的轻量分支。

    以腕关节速度曲线为输入，经一维卷积提取局部动态，再输出 sigmoid 相位。
    训练时用腕速峰值构造的伪相位做监督（见 scripts/train_3dhp.py）。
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
        # 腕关节（左右腕 15、16）的速度代理，拆为 x/y 两个通道
        wrist = x[:, :, [13, 16], :]                     # 协议序：13=wri_L, 16=wri_R
        d = wrist[:, 1:, :, :] - wrist[:, :-1, :, :]     # (B, T-1, 2, 2)
        vel = torch.stack([d[..., 0].abs().mean(dim=-1), d[..., 1].abs().mean(dim=-1)], dim=1)
        vel = torch.nn.functional.pad(vel, (1, 0))       # (B, 2, T)
        h = self.conv(vel)                               # (B, 32, T)
        h = h.permute(0, 2, 1)                           # (B, T, 32)
        return torch.sigmoid(self.out(h))                # (B, T, 1)


def build_model(name: str, num_frames: int = 81, **kwargs) -> nn.Module:
    """模型工厂。"""
    name = name.lower()
    if name in ("ddceformer", "baseline_ddce"):
        return DDCEFormer(num_frames=num_frames, **kwargs)
    if name in ("pabformer", "ours"):
        return PABFormer(num_frames=num_frames, **kwargs)
    raise ValueError(f"未知模型: {name}")
