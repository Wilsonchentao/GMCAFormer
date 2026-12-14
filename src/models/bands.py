"""带通谱注意力（Band-Pass Spectral Attention, BPSA）。

理论动机（详见论文 §3）：
  1) 行随机、非负的注意力矩阵 A，其 lag 分布 mu 的特征函数 mu_hat 满足 |mu_hat(w)| <= 1，
     即"凸组合"结构本身就把注意力限制在低通族里。
  2) 更精确地：若希望增益在某个 w0 > 0 处出现**内点峰**（带通），mu 的支撑集必须近似
     满足"模 2*pi/w0 同余"，即注意力必须以固定的时间步间隔重复地选中若干帧（梳状结构）。
     softmax 注意力由内容相似度驱动，不会自发形成这种同余结构；
     而温度缩放（FiLM）只改变 mu 的展宽（包络），无法创造同余 —— 这正是"只调温度不够用"
     的精确原因。
  3) 因此我们**显式构造**具有梳状同余结构的核：用调制余弦（Gabor）核替换凸组合，
     其 lag 分布的傅里叶变换在直流处为零、在目标频率处达到峰值，从而真正带通。

实现：
  out_t = (1 - lambda_t) * (SoftmaxAttention(q,k) @ v)_t + lambda_t * (Gabor_h conv v)_t
  * lambda_t：逐帧门控，由相位 phi_t 决定（爆发帧打开带通通路）
  * Gabor 核：每个 head 一组可学习 (omega_h, sigma_h, psi_h)，中心频率可按片段的
    预测主频 omega_hat 做匹配偏移（matched filtering）
  * 核做能量归一化（L2），避免有符号核带来的幅值爆炸
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class GaborBank(nn.Module):
    """Gabor 核库（带通谱注意力的核）。

    **相位约定很关键**：核为 g(Δ) = exp(-Δ²/2σ²)·cos(ωΔ+ψ)。只有 ψ = π/2（正交相位，
    即 g(0)=0、核在原点取零）时归一化后的核才有**直流零点**：此时 DC 增益为 0，
    而在载频 ω 处取到峰值，这才是"带通"。若取 ψ = 0，核在原点取最大值，DC 增益等于
    全局峰值，频率响应是**低通**的——带通的主张随即失效。命题 3(a) 给出了这一条件，
    scripts/test_bands.py 对两条性质都做了数值断言。
    """
    """每个 head 一组可学习 Gabor 核；支持按片段主频做中心频率偏移。"""

    def __init__(self, num_heads: int, max_omega: float = math.pi, init_omega=None,
                 init_sigma: float = 2.5, init_psi: float = math.pi / 2):
        super().__init__()
        self.num_heads = num_heads
        self.max_omega = max_omega
        if init_omega is None:
            init_omega = torch.linspace(0.6, 2.4, num_heads)
        self.omega = nn.Parameter(torch.as_tensor(init_omega, dtype=torch.float32).clone())
        self.log_sigma = nn.Parameter(torch.full((num_heads,), math.log(init_sigma)))
        self.psi = nn.Parameter(torch.full((num_heads,), init_psi))
        self.omega_shift = nn.Parameter(torch.zeros(num_heads))


    def circulant_row(self, T: int, omega_hat=None, dtype=torch.float32, device=None):
        """构造循环矩阵首行 g_circ（长度 T），其 FFT 即为 Toeplitz 核的 circulant 嵌入特征值。

        由于 Gabor 包络（高斯）在 |lag| 远大于 sigma 时可忽略，循环嵌入与 Toeplitz
        结构仅在边界上有极小差异，实测不影响频响。
        """
        B = 1 if omega_hat is None else int(omega_hat.shape[0])
        H = self.num_heads
        device = device or self.omega.device
        # 零相位对称延拓：g_circ[k] = g(k) (k<=T//2)，g(k-T) (k>T//2)
        # 这样 C[i,j] = g_circ[(i-j) mod T] 与 Toeplitz 核 G[i,j]=g(i-j) 完全一致
        # 对称(零相位)延拓：row[k] = g(k - T//2)，则 C[i,j]=row[(i-j) mod T] 关于 i-j 对称
        d = torch.arange(T, device=device, dtype=torch.float32) - (T // 2)
        omega = self.omega.unsqueeze(0).expand(B, -1)
        if omega_hat is not None:
            omega = omega + self.omega_shift.unsqueeze(0) * omega_hat.view(B, 1).to(omega.dtype)
        # 上限必须严格小于 pi：在 pi 处 cos(pi*Delta+pi/2) = -sin(pi*Delta) = 0
        # 对所有整数滞后恒为零，归一化后算子退化为零映射（命题 3(a) 的非退化条件）。
        omega = omega.clamp(1e-3, min(self.max_omega, math.pi - 1e-3))
        sigma = self.log_sigma.exp().clamp(0.3, 64.0).view(1, H)
        psi = self.psi.view(1, H)
        env = torch.exp(-0.5 * (d.view(1, 1, T) / sigma.unsqueeze(-1)) ** 2)
        car = torch.cos(omega.unsqueeze(-1) * d.view(1, 1, T) + psi.unsqueeze(-1))
        g = env * car
        # 按循环谱范数归一化：算子范数 = max|FFT(row)| = 1，
        # 于是带通通路同样是压缩算子，且其频率响应峰值不超过 1（与命题 1 的契约性一致）
        spec = torch.fft.rfft(g, dim=-1).abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
        return (g / spec).to(dtype)

    def kernels(self, T: int, omega_hat=None, dtype=torch.float32, device=None) -> torch.Tensor:
        """构造 (B, H, T, T) 的循环嵌入核 C[i,j] = row[(i-j) mod T]。

        与 FFT 实现完全等价：先构造并归一化循环首行，再按循环索引展开为矩阵。
        """
        B = 1 if omega_hat is None else int(omega_hat.shape[0])
        H = self.num_heads
        device = device or self.omega.device
        row = self.circulant_row(T, omega_hat=omega_hat, dtype=torch.float32, device=device)
        lag = torch.arange(T, device=device)[:, None] - torch.arange(T, device=device)[None, :]
        idx = torch.remainder(lag, T)   # 注意: torch 的 % 对负数是 C 语义, 必须用 remainder
        return row[:, :, idx]


class BandPassSpectralAttention(nn.Module):
    """低通（softmax）与带通（Gabor）双通路注意力，按帧混合。"""

    def __init__(self, dim: int, num_heads: int = 8, qkv_bias: bool = True,
                 attn_drop: float = 0.0, proj_drop: float = 0.0,
                 lam_init: float = -1.0, gabor_sigma: float = 2.5):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj_drop = nn.Dropout(proj_drop)
        self.bank = GaborBank(num_heads, init_sigma=gabor_sigma)
        self.lam_a = nn.Parameter(torch.full((num_heads,), lam_init))
        self.lam_b = nn.Parameter(torch.full((num_heads,), 1.0))
        self.last_attn = None

    def _split(self, x: torch.Tensor):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)          # 3, B, H, N, hd
        return qkv[0], qkv[1], qkv[2]

    def forward(self, x: torch.Tensor, phi: torch.Tensor | None = None,
                omega_hat: torch.Tensor | None = None, need_weights: bool = False,
                use_gate: bool = True):
        """x: (B, N, C)；phi: (B, N, 1) 或 (B, N)；omega_hat: (B,)"""
        B, N, C = x.shape
        q, k, v = self._split(x)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        # 始终记录**凸通路**的注意力矩阵：机理实验需要它来测量低通通路的频响
        # （带通通路的频响由 Gabor 核单独给出，见 report_kernel_realisation）。
        self.last_attn = attn.detach()
        low = attn @ v                                # 低通通路（凸组合）
        out = low

        # ---- 带通通路：Gabor 核卷积（循环嵌入 + FFT，O(T log T) 而非 O(T^2 D)）----
        row = self.bank.circulant_row(N, omega_hat=omega_hat, dtype=torch.float32,
                                      device=x.device)                     # (B,H,N)
        lam = torch.fft.rfft(row, dim=-1).unsqueeze(-1)                     # (B,H,F,1)
        v_fft = torch.fft.rfft(v.float(), dim=2)                           # (B,H,F,D)
        band = torch.fft.irfft(lam * v_fft, n=N, dim=2).to(v.dtype)        # (B,H,N,D)

        # 逐帧门控 lambda_t = sigmoid(a_h + b_h * phi_t)
        if phi is None or not use_gate:
            lam = torch.sigmoid(self.lam_a).view(1, -1, 1, 1).expand(B, self.num_heads, N, 1)
        else:
            # stop-gradient：相位变量只由它自己的监督训练。���则主损失会通过
            # 门控把 phi 推向常数 1（"相位劫持"），使相位失去"何时是爆发帧"的语义，
            # 门控退化为常数；这与论文把相位变量交给可编辑决策层的设定相矛盾。
            p = (phi if phi.dim() == 3 else phi.unsqueeze(-1)).detach()  # (B,N,1)
            p = p.permute(0, 2, 1).unsqueeze(-1)               # (B,1,N,1)
            lam = torch.sigmoid(self.lam_a.view(1, -1, 1, 1) + self.lam_b.view(1, -1, 1, 1) * p)
            lam = lam.expand(B, self.num_heads, N, 1)

        mixed = (1.0 - lam) * low + lam * band
        out = mixed.transpose(1, 2).reshape(B, N, C)
        out = self.proj_drop(self.proj(out))
        return out


class GaborBandPath(nn.Module):
    """纯带通残差通路：Gabor 核卷积 + 相位门控，作为**残差**加到 EMA 注意力上。

    与 BandPassSpectralAttention 的区别：这里**不含** softmax 低通通路，只输出
    λ_t · (Gabor ⋆ v)，供双通路 Block 把"凸通路（EMA 注意力）"与"带通通路"分开：
      out = EMA_attn(h) + λ(φ) · Gabor_conv(h)
    这正是论文 §4.4 声称的双通路设计（此前 use_bp 会整体替换 EMA，属实现错误）。
    """

    def __init__(self, dim: int, num_heads: int = 8, gabor_sigma: float = 2.5,
                 lam_init: float = -1.0):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.v_proj = nn.Linear(dim, dim)
        self.proj = nn.Linear(dim, dim)
        self.bank = GaborBank(num_heads, init_sigma=gabor_sigma)
        self.lam_a = nn.Parameter(torch.full((num_heads,), lam_init))
        self.lam_b = nn.Parameter(torch.full((num_heads,), 1.0))

    def forward(self, x: torch.Tensor, phi: torch.Tensor | None = None,
                omega_hat: torch.Tensor | None = None, use_gate: bool = True):
        """x: (B, N, C)；phi: (B, N, 1) 或 (B, N)；omega_hat: (B,)"""
        B, N, C = x.shape
        v = self.v_proj(x).reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        row = self.bank.circulant_row(N, omega_hat=omega_hat, dtype=torch.float32,
                                      device=x.device)                        # (B,H,N)
        lam = torch.fft.rfft(row, dim=-1).unsqueeze(-1)                       # (B,H,F,1)
        v_fft = torch.fft.rfft(v.float(), dim=2)
        band = torch.fft.irfft(lam * v_fft, n=N, dim=2).to(v.dtype)          # (B,H,N,hd)

        if phi is None or not use_gate:
            gate = torch.sigmoid(self.lam_a).view(1, -1, 1, 1).expand(B, self.num_heads, N, 1)
        else:
            p = (phi if phi.dim() == 3 else phi.unsqueeze(-1)).detach()      # (B,N,1)
            p = p.permute(0, 2, 1).unsqueeze(-1)                             # (B,1,N,1)
            gate = torch.sigmoid(self.lam_a.view(1, -1, 1, 1) +
                                 self.lam_b.view(1, -1, 1, 1) * p)
            gate = gate.expand(B, self.num_heads, N, 1)

        out = (gate * band).transpose(1, 2).reshape(B, N, C)
        return self.proj(out)


def bandpass_gain(kernels: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
    """给定 Gabor 核，计算其频率响应 |mu_hat(w)|（用于机理实验）。

    kernels: (B, H, T, T)；freqs: (F,) 角频率；返回 (B, H, F)。
    对每一行 i，把 lag 分布 mu_i(Delta) = K[i, i+Delta] 的特征函数模长算出后对行平均。
    """
    B, H, T, _ = kernels.shape
    lag = torch.arange(T, device=kernels.device) - \
        torch.arange(T, device=kernels.device)[:, None]              # (T,T)
    freqs = torch.as_tensor(freqs, device=kernels.device, dtype=torch.float32)
    phase = torch.exp(-1j * freqs.view(-1, 1, 1) * lag.view(1, T, T))  # (F,T,T)
    resp = torch.einsum("bhij,fij->bhif", kernels.to(phase.dtype), phase)
    return resp.abs().mean(dim=2)
