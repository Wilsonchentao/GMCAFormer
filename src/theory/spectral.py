"""注意力谱分析：命题 1/2 的可观测工具集。

核心量定义（与论文 Proposition 1 一致）：
  对行随机注意力矩阵 A，定义行 i 的时延分布 mu_i(Δ) = a_{i,i+Δ}，
  其特征函数 mu_hat_i(ω) = Σ_Δ mu_i(Δ) e^{iωΔ} 即该行在频率 ω 的复增益，
  增益幅度 g_i(ω) = |mu_hat_i(ω)| ≤ 1。

  * g_i(ω) 随 ω 增大而下降 —— 低通特性
  * 注意力分布越均匀（熵越大），高频衰减越强
  * L 层复合时，增益以乘积方式衰减
  * 有效带宽 B 定义为满足 g(ω) ≥ 1/√2 的最大 ω
"""

from __future__ import annotations

import numpy as np
import torch


def lag_distribution(attn_row: np.ndarray) -> np.ndarray:
    """由一行注意力权重得到时延分布 mu(d) = a_{i, i+d}（循环）。"""
    L = attn_row.shape[0]
    q = np.arange(L)
    mu = np.zeros(L)
    for d in range(L):
        mu[d] = attn_row[(q + d) % L]
    return mu


def characteristic_function(mu: np.ndarray, freqs: np.ndarray) -> np.ndarray:
    """mu_hat(ω) = Σ_Δ mu(Δ) e^{-iωΔ}（符号约定不影响幅度）。"""
    lags = np.arange(len(mu))
    phase = np.exp(-1j * np.outer(freqs, lags))
    return phase @ mu


def gain_curve(attn: np.ndarray, freqs: np.ndarray) -> np.ndarray:
    """给定注意力矩阵 (L, L) / (N, L, L) / (B, H, L, L)，返回平均增益曲线 (N, F)。

    第 i 个查询对第 i+d 帧的滞后权重为 mu_i(d) = A[i, (i+d) mod L]；
    该行的增益为 g_i(w) = |sum_d mu_i(d) e^{-i w d}|。返回前对**查询行**取平均，
    再由 mean_gain_curve 对**样本**取平均。

    注意：查询行索引与样本索引必须分开处理；早前的实现把二者混用（用样本下标
    去索引查询行），在 (B,H,L,L) 输入下会越界，且算出的滞后分布并非注意力矩阵
    的真实滞后分布。
    """
    A = np.asarray(attn, dtype=np.float64)
    if A.ndim == 2:
        A = A[None]
    if A.ndim > 3:
        A = A.reshape(-1, A.shape[-2], A.shape[-1])
    N, L, _ = A.shape
    idx = (np.arange(L)[:, None] + np.arange(L)[None, :]) % L   # [i, d] -> (i+d) % L
    mu = np.take_along_axis(A, np.broadcast_to(idx, (N, L, L)), axis=2)  # (N, rows, lags)
    phase = np.exp(-1j * np.outer(np.asarray(freqs, dtype=np.float64),
                                  np.arange(L)))                # (F, L)
    cf = np.einsum("nid,fd->nif", mu, phase)                    # (N, rows, F)
    return np.abs(cf).mean(axis=1)                              # (N, F)


def mean_gain_curve(attn: np.ndarray, freqs: np.ndarray) -> np.ndarray:
    """整段序列上的平均增益曲线。"""
    return gain_curve(attn, freqs).mean(axis=0)


def effective_bandwidth(gain: np.ndarray, freqs: np.ndarray,
                        level: float = 1.0 / np.sqrt(2)) -> float:
    """有效带宽：满足 gain >= level 的最大频率。"""
    ok = gain >= level
    if not ok.any():
        return 0.0
    return float(freqs[int(np.max(np.where(ok)))])


def attention_entropy(attn_row: np.ndarray) -> float:
    """注意力行分布的归一化香农熵。"""
    p = np.asarray(attn_row, dtype=np.float64)
    p = p[p > 0]
    if p.size == 0:
        return 0.0
    h = -(p * np.log(p)).sum()
    return float(h / np.log(len(attn_row)))


def spectral_decay_slope(gain: np.ndarray, freqs: np.ndarray) -> float:
    """高频段增益的对数斜率（越负衰减越快），用于预测 3 的相关性分析。"""
    mask = freqs > 0
    f, g = freqs[mask], np.maximum(gain[mask], 1e-12)
    if f.size < 2:
        return 0.0
    return float(np.polyfit(np.log(f), np.log(g), 1)[0])


def composite_gain(gains: list) -> np.ndarray:
    """多层复合增益（逐元素相乘，对应 Proposition 1(d)）。"""
    out = np.asarray(gains[0], dtype=np.float64).copy()
    for g in gains[1:]:
        out = out * np.asarray(g, dtype=np.float64)
    return out


# --------------------------------------------------------------------------- #
# 合成扫频：直接测量模型对各频率输入的响应幅度
# --------------------------------------------------------------------------- #
def synthetic_pose_batch(batch: int, frames: int, joints: int, omega: float,
                         amplitude: float = 1.0) -> torch.Tensor:
    """构造多关节正弦轨迹 (B, T, J, 2)，各关节同频不同相。"""
    phase_offsets = torch.linspace(0, np.pi, joints)
    t = torch.arange(frames, dtype=torch.float32)
    w = torch.tensor(float(omega), dtype=torch.float32)
    out = torch.empty(batch, frames, joints, 2)
    for j in range(joints):
        ph = phase_offsets[j]
        out[:, :, j, 0] = amplitude * torch.sin(w * t + ph)
        out[:, :, j, 1] = amplitude * torch.cos(w * t + ph)
    return out


def spectral_amplitude(signal: np.ndarray, omega: float) -> float:
    """取信号在给定角频率处的幅度（单边谱，Hanning 窗）。"""
    x = np.asarray(signal, dtype=np.float64)
    x = x - x.mean()
    win = np.hanning(len(x))
    spec = np.fft.rfft(x * win)
    freqs = np.fft.rfftfreq(len(x), d=1.0) * 2 * np.pi
    idx = int(np.argmin(np.abs(freqs - omega)))
    return float(2.0 * np.abs(spec[idx]) / max(win.sum(), 1e-8))


def sweep_response(model, freqs: np.ndarray, batch: int = 4, frames: int = 81,
                   joints: int = 17, phi: float | None = None, device: str = "cuda",
                   amplitude: float = 1.0) -> np.ndarray:
    """扫频测量模型输出对输入频率的响应增益。

    phi 非空时把逐帧相位强制设为该常数，用于对比"爆发相位"与"静默相位"两种带宽状态。
    返回每个频率上的输出/输入幅度比。
    """
    model.eval()
    gains = np.zeros(len(freqs))
    with torch.no_grad():
        for i, w in enumerate(freqs):
            x = synthetic_pose_batch(batch, frames, joints, w, amplitude).to(device)
            phi_override = None
            if phi is not None:
                phi_override = torch.full((batch, frames, 1), float(phi), device=device)
            with torch.autocast("cuda", dtype=torch.float16,
                                enabled=str(device).startswith("cuda")):
                out = model(x, phi_override=phi_override)
            out = out.float().cpu().numpy()
            amp_out = np.mean([spectral_amplitude(out[b, :, 0, 0], w) for b in range(out.shape[0])])
            gains[i] = amp_out / amplitude
    model.train()
    return gains
