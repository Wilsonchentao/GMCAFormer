"""3DHP / H36M 训练与评测脚本。

用法：
    python scripts/train_3dhp.py --model ddceformer --chunk-length 81 --epochs 60 --seed 0
    python scripts/train_3dhp.py --model pabformer   --chunk-length 81 --epochs 60 --seed 0
    python scripts/train_3dhp.py --dataset h36m --model mastformer --epochs 60 --seed 0

产物：
    results/<dataset>/<run_name>/best.pt          最佳权重
    results/<dataset>/<run_name>/last.pt          断点续训快照（模型+优化器+调度器+EMA+历史）
    results/<dataset>/<run_name>/metrics.json     逐 epoch 指标与最终汇总
    results/<dataset>/<run_name>/config.json      完整配置快照

断点续训：
    默认 --resume auto：若 last.pt 存在，则从其中记录的 epoch+1 继续，并恢复
    优化器 / 学习率调度器 / AMP scaler / EMA / 历史记录 / 随机数状态。
    架构参数（模型、层数、维度、头数、帧长、数据集）不一致时拒绝续训并报差异；
    仅 epochs / lr 这类非结构参数变化时提示后继续（用于"延长训练预算"）。
"""

from __future__ import annotations

import argparse
import atexit
import copy
import json
import math
import os
import random
import threading
import time
from collections import OrderedDict, defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT))

from src.data.three_dhp import build_dataloaders as build_3dhp_loaders  # noqa: E402
from src.eval.metrics import MetricAccumulator  # noqa: E402
from src.models.loss import CompositeLoss, pseudo_phase, wrist_speed_from_2d  # noqa: E402
from src.models.pabformer import build_model  # noqa: E402


def build_dataloaders(dataset: str, root: str, **kwargs):
    """按数据集分派数据加载器（接口一致）。"""
    if dataset == "3dhp":
        return build_3dhp_loaders(root, **kwargs)
    if dataset == "h36m":
        from src.data.h36m import build_dataloaders as build_h36m_loaders
        return build_h36m_loaders(root, **kwargs)
    if dataset == "ap3d":
        from src.data.ap3d import build_dataloaders as build_ap3d_loaders
        return build_ap3d_loaders(root, **kwargs)
    raise ValueError(f"未知数据集: {dataset}")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


#: 决定网络结构 / 优化对象的参数。这些与断点不一致时续训没有意义，必须拒绝。
ARCH_KEYS = ("model", "dataset", "chunk_length", "depth", "embed_dim_ratio",
             "num_heads", "ema_k", "ema_g", "fusion", "no_ema", "no_conv",
             "no_film", "no_band_gate", "no_freq_match", "distal_enhance",
             "no_adaptive", "const_kappa", "per_joint_kappa",
             "scalar_kappa", "joint_bias", "bias_mode", "bias_gamma", "bias_scale",
             "hard_mask", "vel_input",
             # 数据侧：2D 来源、验证集切分、随机种子都会改变"在优化什么"，
             # 跨这些差异续训等于把两条不同的曲线拼起来，必须拒绝
             "seed", "two_d", "val_mode", "val_stride", "val_subjects",
             "no_holdout_val",
             # 锚点监督改变了"在优化什么"（Jev 标签 vs 弱标签），续训必须一致
             "anchor_file", "anchor_weight", "anchor_fallback", "anchor_focus")
#: 允许变化的参数（延长训练预算、调小学习率等），只提示不阻断。
SOFT_KEYS = ("epochs", "lr", "decay", "schedule", "warmup_epochs", "batch_size",
             "eval_every", "patience", "lambda_s", "lambda_v")


def _atomic_save(obj, path: Path) -> None:
    """先写 .tmp 再原子替换。

    直接 torch.save 到目标文件时，若训练被 kill（或磁盘满）会留下半个体积的坏
    checkpoint——而它恰好是续训唯一依赖的文件。原子替换保证"要么旧的全的，要么新的全的"。
    """
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _to_cpu(obj):
    """递归把结构里的 tensor 换成独立的 CPU 副本，python 对象深拷贝。

    背景：state_dict() 返回的是**指向训练张量的视图**，后台线程写盘期间主线程正在
    更新参数，若直接共享会因为 copy=True 之外的原地写而读到撕裂的权重。这里一次性
    拷成 CPU 副本，之后主子线程再无共享可变状态（optimizer 的动量 / history 的
    append 同理）。
    """
    if torch.is_tensor(obj):
        return obj.detach().to("cpu", copy=True)
    if isinstance(obj, OrderedDict):     # state_dict 的类型要原样保留，逐字节等价
        return OrderedDict((k, _to_cpu(v)) for k, v in obj.items())
    if isinstance(obj, defaultdict):     # optimizer.state_dict()["state"]
        out = defaultdict(obj.default_factory)
        out.update((k, _to_cpu(v)) for k, v in obj.items())
        return out
    if isinstance(obj, dict):
        return {k: _to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_cpu(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_to_cpu(v) for v in obj)
    return copy.deepcopy(obj)


class _AsyncSaver:
    """单槽后台写盘器：last.pt 的 torch.save 与下一个 epoch 的训练重叠。

    正确性约定（与同步实现逐项等价）：
    * payload 是**完整**的一份断点，字段与同步版完全一致（模型 / EMA / 优化器 /
      调度器 / scaler / history / best / no_improve / args / RNG），所以 last.pt
      的读取方（--resume auto）无需任何改动；
    * 快照在主线程完成（GPU→CPU 拷贝必须留在原线程），后台线程只做纯 CPU 的
      torch.save + 原子替换；
    * 若上一份还在写盘，新的快照**覆盖待写槽**：旧快照 epoch 更小，丢弃无损（每份
      都是全量状态，不依赖前一份）；正在写的那份不会被打断，所以磁盘上永远是
      "某个完整 epoch"；
    * close() 会阻塞到全部写完，进程正常退出（含未捕获异常 / KeyboardInterrupt）
      时也保证最后一份落盘。
    """

    def __init__(self, name: str = "ckpt"):
        self.name = name
        self._cond = threading.Condition()
        self._pending: tuple | None = None
        self._busy = False
        self._stop = False
        self._err: BaseException | None = None
        self._n = 0
        self._t = 0.0
        self._closed = False
        self._th = threading.Thread(target=self._loop, name=name, daemon=True)
        self._th.start()
        atexit.register(self.close)     # 崩溃/异常退出时兜底，避免丢掉最后一次快照

    def _loop(self) -> None:
        while True:
            with self._cond:
                while self._pending is None and not self._stop:
                    self._cond.wait()
                if self._pending is None:      # 只有 stop 才会走到这里
                    return
                payload, path = self._pending
                self._pending = None
                self._busy = True
            t0 = time.time()
            err: BaseException | None = None
            try:
                _atomic_save(payload, path)
            except BaseException as e:          # 磁盘满 / 权限等
                err = e
            with self._cond:
                self._busy = False
                if err is None:
                    self._n += 1
                    self._t += time.time() - t0
                else:
                    self._err = err
                self._cond.notify_all()
            if err is not None:
                print(f"[断点] 后台写盘失败：{err}", flush=True)

    def submit(self, payload, path: Path) -> None:
        """提交一份已快照好的断点（不阻塞，除非上一次失败需要上报）。"""
        with self._cond:
            if self._err is not None:
                raise RuntimeError(f"[断点] 上一次后台写盘失败：{self._err}")
            if self._closed:
                raise RuntimeError("[断点] saver 已关闭，无法再提交")
            self._pending = (payload, path)
            self._cond.notify_all()

    def close(self) -> None:
        """等待队列清空并停止后台线程；幂等，重复调用安全。"""
        with self._cond:
            if self._closed:
                return
            self._closed = True
            # 用带超时的 wait 轮询：正常情况下 _loop 完成即 notify，这里只为避免
            # 后台线程意外死亡时 close() 永久挂起
            while self._pending is not None or self._busy:
                self._cond.wait(0.5)
            self._stop = True
            self._cond.notify_all()
        self._th.join(timeout=600)
        if self._n:
            print(f"[断点] 后台落盘 {self._n} 次，累计 {self._t:.1f}s（与训练重叠，不占主线程）",
                  flush=True)
        if self._err is not None:
            print(f"[断点] 警告：最后一次后台写盘失败（{self._err}），"
                  f"last.pt 可能落后一个 epoch", flush=True)


def _rng_state() -> dict:
    s = {"python": random.getstate(), "numpy": np.random.get_state(),
         "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        s["cuda"] = torch.cuda.get_rng_state_all()
    return s


def _restore_rng(s: dict | None) -> None:
    if not s:
        return
    try:
        random.setstate(s["python"])
        np.random.set_state(s["numpy"])
        torch.set_rng_state(s["torch"])
        if torch.cuda.is_available() and s.get("cuda"):
            torch.cuda.set_rng_state_all(s["cuda"])
        print("[续训] 已恢复随机数状态")
    except Exception as e:      # 版本差异导致 state 格式不符时不该让整个续训失败
        print(f"[续训] 随机数状态恢复失败（不影响正确性，仅影响逐位可复现）：{e}")


def _anchor_key(seq) -> str:
    """把 dataloader 的 seq（str 或 tuple）统一成锚点表里的 key。"""
    if isinstance(seq, (tuple, list)):
        return " ".join(str(x) for x in seq)
    return str(seq)


def _chunk_anchor_labels(seqs, starts, anchor_map: dict, chunk_length: int,
                         x: torch.Tensor, fallback: str = "heuristic") -> torch.Tensor:
    """为每个块取一个锚点帧（块内相对位置），-1 表示该块无监督。

    Jev 的锚点是"全局帧号"，块只覆盖其中 81/243 帧，所以按块裁剪后取离块中心最近
    的那个；同一块内有多个锚点时也只监督主锚点（其余交回主干损失）。
    """
    B = len(seqs) if seqs is not None else x.shape[0]
    labels = torch.full((B,), -1, dtype=torch.long, device=x.device)
    mid = chunk_length // 2
    if anchor_map and seqs is not None and starts is not None:
        for i, (s, st) in enumerate(zip(seqs, starts)):
            st = int(st)
            if st < 0:
                continue
            frames = anchor_map.get(_anchor_key(s))
            if not frames:
                continue
            cand = [int(f) - st for f in frames if st <= int(f) < st + chunk_length]
            if cand:
                labels[i] = min(cand, key=lambda r: abs(r - mid))
    if fallback == "heuristic":
        # 无 Jev 标签的块用腕速峰值作弱标签（与定义 2 的确定性相位同源）
        wrist = x[:, :, [13, 16], :]
        v = (wrist[:, 1:] - wrist[:, :-1]).norm(dim=-1).mean(dim=-1)   # (B,T-1)
        peak = (v.argmax(dim=1) + 1).clamp(max=chunk_length - 1)
        labels = torch.where(labels < 0, peak.to(labels.dtype), labels)
    return labels


def _config_diffs(saved: dict, args, keys) -> list[str]:
    out = []
    for k in keys:
        a, b = saved.get(k), getattr(args, k, None)
        if a != b:
            out.append(f"{k}: 断点={a} 当前={b}")
    return out


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="pabformer",
                    choices=["ddceformer", "ddceformer_lite", "pabformer", "pabformer_bp", "pabformer_dual",
                             "pabformer_vfilm", "pabformer_dualv", "mastformer", "japaformer",
                             "japaformer_e", "smkformer", "mixste"])
    ap.add_argument("--dataset", default="3dhp", choices=["3dhp", "h36m", "ap3d"],
                    help="训练/评测数据集")
    ap.add_argument("--distal-enhance", action="store_true",
                    help="启用远端关节增强（Distal Enhancement，MASTFormer-DE）")
    ap.add_argument("--no-adaptive", action="store_true",
                    help="消融 A2：关闭式(4) 的 κ 驱动融合调制（α_t 退化为常数）")
    ap.add_argument("--const-kappa", action="store_true",
                    help="消融 A6：将 κ_t 固定为 0.5，排除额外参数的解释")
    ap.add_argument("--per-joint-kappa", action="store_true",
                    help="逐关节运动能量 κ_{t,j}：每个关节独立的融合系数（V2）")
    ap.add_argument("--scalar-kappa", action="store_true",
                    help="κ 门控退化为标量 η_κ（每层 1 参数，替代原 MLP 的 49 参数）")
    ap.add_argument("--joint-bias", action="store_true",
                    help="在融合注意力上加骨骼拓扑先验偏置（每层 289 参数）")
    ap.add_argument("--bias-mode", default="topo", choices=["topo", "free", "zero", "randn"],
                    help="joint_bias 的初始化方式：topo=骨骼跳数先验；"
                         "zero=零初始化（真正的容量对照）；"
                         "randn=小幅随机（σ=bias-scale）；"
                         "free=跳数取值随机重排（对抗性初始化，不是容量对照）")
    ap.add_argument("--bias-scale", type=float, default=0.02,
                    help="bias-mode=randn 时的随机初始化标准差")
    ap.add_argument("--bias-gamma", type=float, default=0.6,
                    help="拓扑偏置的跳数衰减率 γ（bias = -γ·max(0,hop-1)）。"
                         "γ sweep 用；默认 0.6 与历史 run 一致")
    ap.add_argument("--hard-mask", action="store_true",
                    help="γ sweep 上端点：hop>1 的关节对一律强惩罚（等价 γ=∞）")
    ap.add_argument("--vel-input", action="store_true",
                    help="输入拼接一阶差分速度通道 [x,y,dx,dy]（embed 层 +2d 参数）")
    ap.add_argument("--no-holdout-val", action="store_true",
                    help="关闭内部验证集（等价于 --val-mode none）：best.pt 按测试集选择，仅用于复现历史结果")
    ap.add_argument("--val-mode", default="chunk", choices=["chunk", "subject", "none"],
                    help="内部验证集切分：chunk=块级 1/val-stride（默认，训练数据量与官方协议一致）；"
                         "subject=S7/S8 整受试者留出（训练少 25%%）；none=不用验证集")
    ap.add_argument("--val-stride", type=int, default=8,
                    help="val-mode=chunk 时每隔多少块取 1 块做验证（8 即 12.5%%）")
    ap.add_argument("--val-subjects", default="S7,S8",
                    help="val-mode=subject 时留作验证集的受试者，逗号分隔（默认 S7,S8）")
    ap.add_argument("--amp", default="auto", choices=["auto", "fp16", "bf16", "fp32"],
                    help="训练/评测精度：auto=SM≥8 用 bf16、更老的卡用 fp16；fp32 关闭 autocast")
    ap.add_argument("--cudnn-benchmark", dest="cudnn_benchmark", action="store_true", default=True,
                    help="固定输入形状下让 cuDNN 自动选最快卷积算法（默认开）")
    ap.add_argument("--no-cudnn-benchmark", dest="cudnn_benchmark", action="store_false")
    ap.add_argument("--patience", type=int, default=15,
                    help="早停耐心：验证集 MPJPE 连续 N 次评估无改善即停止（0 表示不早停）")
    ap.add_argument("--ema", action="store_true",
                    help="启用训练权重 EMA（Polyak 平均），评估时取 raw/EMA 较优者")
    ap.add_argument("--ema-decay", type=float, default=0.999,
                    help="权重 EMA 衰减系数")
    ap.add_argument("--two-d", default="",
                    help="用指定 npz 覆盖 2D 输入（文件名不带 .npz，放在 data/3dhp/ 下）；"
                         "oracle2d = 用 3D 真值投影出的无噪声 2D，仅作 2D 质量上限探针")
    ap.add_argument("--data-root", default=None,
                    help="数据目录；默认 data/3dhp 或 data（h36m）")
    ap.add_argument("--chunk-length", type=int, default=81)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--eval-batch-size", type=int, default=0,
                    help="验证/测试批大小（0 = 与训练批大小相同）；大模型评测时要调小以免显存溢出")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--lr", type=float, default=4e-5)
    ap.add_argument("--decay", type=float, default=0.96)
    ap.add_argument("--schedule", default="cosine", choices=["cosine", "exp"])
    ap.add_argument("--warmup-epochs", type=int, default=3)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--embed-dim-ratio", type=int, default=32)
    ap.add_argument("--num-heads", type=int, default=8)
    ap.add_argument("--ema-k", type=float, default=0.75)
    ap.add_argument("--ema-g", type=float, default=1.5)
    ap.add_argument("--fusion", default="cross", choices=["cross", "concat", "gated"])
    ap.add_argument("--no-ema", action="store_true")
    ap.add_argument("--no-conv", action="store_true")
    ap.add_argument("--no-film", action="store_true", help="消融：关闭相位自适应带宽调制")
    ap.add_argument("--no-band-gate", action="store_true", help="消融：带通门控恒定（时间非选择）")
    ap.add_argument("--no-freq-match", action="store_true", help="消融：关闭频率匹配（固定频带）")
    ap.add_argument("--temporal-dim-ratio", type=int, default=32)
    ap.add_argument("--lambda-s", type=float, default=0.5)
    ap.add_argument("--lambda-v", type=float, default=0.5)
    ap.add_argument("--lambda-phi", type=float, default=0.1)
    ap.add_argument("--joint-alpha", type=float, default=0.0,
                    help="远端关节加权系数（>0 开启，如 0.35）；按运动链深度加权")
    ap.add_argument("--burst-alpha", type=float, default=0.0,
                    help="burst 帧（腕速峰值）加权系数（>0 开启，如 1.0）")
    ap.add_argument("--tau", type=float, default=6.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--num-workers", type=int, default=6)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "3dhp"))
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--max-steps-per-epoch", type=int, default=0, help=">0 时截断 epoch，用于冒烟测试")
    ap.add_argument("--resume", default="auto", choices=["auto", "off"],
                    help="断点续训：auto=存在 last.pt 就从断点继续（默认）；off=忽略断点从头训练")
    ap.add_argument("--save-every", type=int, default=1,
                    help="每 N 个 epoch 写一次 last.pt（0 表示只在训练结束时写）")
    ap.add_argument("--ckpt-async", default="on", choices=["on", "off"],
                    help="last.pt 异步写盘：on=主线程只做 GPU→CPU 快照，torch.save 在后台线程"
                         "（与下一个 epoch 重叠，断点内容与 off 完全一致）；off=同步写盘（旧行为）")
    ap.add_argument("--anchor-file", default=None,
                    help="Jev 标注的锚点表（json，{\"anchors\": {seq: [全局帧号,...]}}）；"
                         "仅 japaformer 使用，作为锚点定位头的监督信号")
    ap.add_argument("--anchor-weight", type=float, default=0.2,
                    help="锚点交叉熵损失权重（0=关闭，退化为纯 MASTFormer+相位门控）")
    ap.add_argument("--anchor-fallback", default="heuristic", choices=["heuristic", "none"],
                    help="没有 Jev 标签的块如何取监督：heuristic=腕速峰值弱标签（保证全覆盖）；"
                         "none=仅用 Jev 标注过的块（其余掩码）")
    ap.add_argument("--anchor-focus", type=float, default=0.0,
                    help="锚点聚焦损失权重：对 Jev 定位的冲击帧附近误差额外加权（0=关闭）。"
                         "纯损失项，不增加推理开销")
    return ap.parse_args()


JOINTS_LEFT = [11, 12, 13, 4, 5, 6]      # 协议序：LSho, LElb, LWri, LHip, LKnee, LAnkle
JOINTS_RIGHT = [14, 15, 16, 1, 2, 3]     # 协议序：RSho, RElb, RWri, RHip, RKnee, RAnkle


def resolve_amp(mode: str, device) -> "torch.dtype | None":
    """决定混合精度策略。

    * auto（默认）：Ampere 及以上（SM≥8.0，如 A100/3090/4090）用 bf16，
      更老的卡（SM7.5，如 2080 Ti）用 fp16。Turing 有原生 fp16 张量核，
      但没有 bf16 张量核，bf16 在 2080 Ti 上只能走仿真，反而更慢。
    * fp16 / bf16 / fp32：强制指定；fp32 彻底关闭 autocast。
    返回 None 表示纯 fp32。
    """
    if device.type != "cuda":
        return None
    if mode == "fp32":
        return None
    if mode == "fp16":
        return torch.float16
    if mode == "bf16":
        return torch.bfloat16
    major, _ = torch.cuda.get_device_capability(device)
    return torch.bfloat16 if major >= 8 else torch.float16


@torch.no_grad()
def evaluate(model, loader, device, use_phase: bool, flip_tta: bool = True,
             amp_dtype: "torch.dtype | None" = torch.float16):
    """评测；默认使用水平翻转测试时增强（与 MixSTE/DDCEFormer 的评测口径一致）。"""
    model.eval()
    acc = MetricAccumulator()
    for batch in loader:
        x = batch["input_2D"].to(device, non_blocking=True)
        y = batch["target_3D"].to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            out = model(x)
            if flip_tta:
                xf = x.clone()
                xf[:, :, :, 0] *= -1
                xf[:, :, JOINTS_LEFT + JOINTS_RIGHT] = xf[:, :, JOINTS_RIGHT + JOINTS_LEFT]
                outf = model(xf)
                outf[:, :, :, 0] *= -1
                outf[:, :, JOINTS_LEFT + JOINTS_RIGHT] = outf[:, :, JOINTS_RIGHT + JOINTS_LEFT]
                out = (out + outf) / 2
        out_mm = out.float() * 1000.0
        acc.update(out_mm.cpu().numpy(), y.float().cpu().numpy(),
                   batch.get("seq"), batch.get("valid"))
    model.train()
    return acc.summary()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = bool(args.cudnn_benchmark)
    amp_dt = resolve_amp(args.amp, device)
    print(f"[精度] autocast={amp_dt if amp_dt is not None else 'fp32(关闭)'} | "
          f"cudnn.benchmark={args.cudnn_benchmark}")

    if args.data_root is None:
        args.data_root = str(ROOT / {"3dhp": "data/3dhp", "ap3d": "data/ap3d",
                                     "h36m": "data"}[args.dataset])
    if args.out_dir is None or args.out_dir == str(ROOT / "results" / "3dhp"):
        args.out_dir = str(ROOT / "results" / args.dataset)

    run_name = args.run_name or f"{args.model}_T{args.chunk_length}_s{args.seed}"
    out_dir = Path(args.out_dir) / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(args), ensure_ascii=False, indent=2))

    # ---------------- 断点续训：先决定从哪个 epoch 开始 ----------------
    ckpt_path = out_dir / "last.pt"
    ckpt = None
    start_epoch = 0
    if args.resume == "auto" and ckpt_path.exists():
        try:
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        except Exception as e:
            print(f"[续训] last.pt 读取失败（{e}），忽略断点从头训练")
            ckpt = None
    if ckpt is not None:
        hard = _config_diffs(ckpt.get("args") or {}, args, ARCH_KEYS)
        if hard:
            raise SystemExit(
                "[续训] 架构/数据配置与断点不一致，拒绝续训。如确需从头训练请加 --resume off：\n  "
                + "\n  ".join(hard))
        soft = _config_diffs(ckpt.get("args") or {}, args, SOFT_KEYS)
        if soft:
            print("[续训] 以下非结构性参数与断点不同（允许，用于延长预算或微调）：\n  "
                  + "\n  ".join(soft))
        start_epoch = int(ckpt.get("epoch", -1)) + 1
        mt = time.strftime("%F %T", time.localtime(ckpt_path.stat().st_mtime))
        if start_epoch >= args.epochs:
            done = out_dir / "metrics.json"
            if done.exists():
                print(f"[续训] 该 run 已完成（{start_epoch} epoch，metrics.json 已存在），"
                      f"跳过。如需重跑请加 --resume off")
                return
            print(f"[续训] 断点已训练到 epoch {start_epoch}（预算 {args.epochs}），"
                  f"直接进入收尾评估；断点写入于 {mt}")
        else:
            print(f"[续训] 从 epoch {start_epoch}/{args.epochs} 继续，断点写入于 {mt}")

    two_d_path = (str(ROOT / "data" / "3dhp" / f"{args.two_d}.npz") if args.two_d else None)
    val_mode = "none" if args.no_holdout_val else args.val_mode
    use_val = val_mode != "none" or args.dataset == "ap3d"   # AP3D 自带 valid 划分
    val_loader = None
    if use_val:
        val_subs = tuple(s.strip() for s in args.val_subjects.split(",") if s.strip())
        train_loader, val_loader, test_loader, train_set, val_set, test_set = build_dataloaders(
            args.dataset, args.data_root,
            chunk_length=args.chunk_length, batch_size=args.batch_size,
            test_batch_size=(args.eval_batch_size or args.batch_size),
            num_workers=args.num_workers, seed=args.seed,
            with_val=True, val_subjects=val_subs, val_mode=val_mode,
            val_stride=args.val_stride, two_d_path=two_d_path)
        print(f"[数据] 训练 {len(train_set)} | 验证 {len(val_set)} | 测试 {len(test_set)} | 设备 {device}")
        print(f"[协议] 模型选择仅用内部验证集（{val_mode}）；测试集只在训练结束后评估一次")
    else:
        train_loader, test_loader, train_set, test_set = build_dataloaders(
            args.dataset, args.data_root,
            chunk_length=args.chunk_length, batch_size=args.batch_size,
            test_batch_size=(args.eval_batch_size or args.batch_size),
            num_workers=args.num_workers, seed=args.seed,
            two_d_path=two_d_path)
        print(f"[数据] 训练序列 {len(train_set)} | 测试序列 {len(test_set)} | 设备 {device}")
        print("[协议] 警告：未启用验证集，best.pt 将按测试集选择（数据泄漏）")

    model = build_model(
        args.model,
        num_frames=args.chunk_length,
        depth=args.depth,
        embed_dim=args.embed_dim_ratio,
        num_heads=args.num_heads,
        ema_k=args.ema_k,
        ema_g=args.ema_g,
        use_ema=not args.no_ema,
        conv_enabled=not args.no_conv,
        fusion=args.fusion,
        use_film=(not args.no_film),
        band_gate=(not args.no_band_gate),
        freq_match=(not args.no_freq_match),
        distal_enhance=args.distal_enhance,
        phase_tau=args.tau,          # 门控使用的确定性相��与相位损失同尺度
        no_adaptive=args.no_adaptive,
        const_kappa=args.const_kappa,
        per_joint_kappa=args.per_joint_kappa,
        scalar_kappa=args.scalar_kappa,
        joint_bias=args.joint_bias,
        bias_mode=args.bias_mode,
        # hard-mask 是 γ sweep 的上端点，用 inf 交给 bone_graph_bias 处理
        bias_gamma=(float("inf") if args.hard_mask else args.bias_gamma),
        bias_scale=args.bias_scale,
        vel_input=args.vel_input,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[模型] {args.model} 参数量 {n_params/1e6:.2f} M")

    # ---------------- Jev 锚点表（japaformer 的锚点定位头监督） ----------------
    anchor_map: dict = {}
    if args.anchor_file:
        raw = json.loads(Path(args.anchor_file).read_text(encoding="utf-8"))
        anchor_map = (raw.get("anchors") or {}) if isinstance(raw, dict) else {}
        print(f"[锚点] 载入 {len(anchor_map)} 条序列 / "
              f"{sum(len(v) for v in anchor_map.values())} 个 Jev 锚点")
    elif args.model == "japaformer" and args.anchor_weight > 0:
        print("[锚点] 未提供 --anchor-file：锚点头仅用腕速峰值弱标签训练")
    if ckpt is not None:
        try:
            model.load_state_dict(ckpt["model"])
            print("[续训] 已恢复模型权重")
        except Exception as e:
            raise SystemExit(f"[续训] 模型权重与当前结构不匹配：{e}")

    criterion = CompositeLoss(
        lambda_s=args.lambda_s, lambda_v=args.lambda_v, lambda_phi=args.lambda_phi,
        joint_alpha=args.joint_alpha, burst_alpha=args.burst_alpha,
        # 相位监督必须对**两个**相位条件化模型都开启：
        #   pabformer     —— 温度变体（消融 i）
        #   pabformer_bp  —— 本文完整方法（门控 λ_t = σ(a + b·φ) 依赖该相位）
        # 此前只对 pabformer 开启，导致主方法的相位头无监督、塌缩为常数 1，
        # 门控退化为常数，"相位自适应"机制实际失效。
        use_phase=(args.model in ("pabformer", "pabformer_bp")),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    if args.schedule == "cosine":
        def lr_lambda(ep):
            if ep < args.warmup_epochs:
                return (ep + 1) / max(1, args.warmup_epochs)
            prog = (ep - args.warmup_epochs) / max(1, args.epochs - args.warmup_epochs)
            return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    else:
        scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=args.decay)
    # 只有 fp16 需要 loss scaling；bf16 与 fp32 的动态范围足够，不缩放
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dt == torch.float16))

    # 权重 EMA（Polyak 平均）：对 30 epoch 的短预算尤其有效，可平滑后期震荡
    ema_model = None
    if args.ema:
        ema_model = copy.deepcopy(model).eval()
        for p in ema_model.parameters():
            p.requires_grad_(False)
        print(f"[EMA] 已启用，decay={args.ema_decay}")

    # ---------------- 恢复优化器 / 调度器 / scaler / EMA ----------------
    if ckpt is not None:
        try:
            optimizer.load_state_dict(ckpt["optimizer"])
            scheduler.load_state_dict(ckpt["scheduler"])
            if ckpt.get("scaler"):
                scaler.load_state_dict(ckpt["scaler"])
            if ema_model is not None and ckpt.get("ema") is not None:
                ema_model.load_state_dict(ckpt["ema"])
            print("[续训] 已恢复优化器 / 调度器 / AMP scaler"
                  + (" / EMA 权重" if ema_model is not None else ""))
        except Exception as e:
            raise SystemExit(f"[续训] 优化器状态恢复失败：{e}")

    history = list(ckpt.get("history") or []) if ckpt is not None else []
    best = dict(ckpt.get("best") or {"MPJPE": float("inf")}) if ckpt is not None \
        else {"MPJPE": float("inf")}
    no_improve = int(ckpt.get("no_improve") or 0) if ckpt is not None else 0
    best_state: dict | None = None
    if ckpt is not None and (out_dir / "best.pt").exists():
        try:
            bp = torch.load(out_dir / "best.pt", map_location="cpu", weights_only=False)
            best_state = bp.get("model")
            print(f"[续训] 已载入 best.pt（epoch {bp.get('epoch')}，"
                  f"Val MPJPE {best.get('MPJPE', float('nan')):.2f}）")
        except Exception as e:
            print(f"[续训] best.pt 读取失败（{e}），将由后续评估重新产生")
    # 累计已训练时长，使 total_time_min 反映整个 run 的真实开销
    t_start = time.time() - sum(float(h.get("epoch_time_s") or 0) for h in history)
    _restore_rng(ckpt.get("rng") if ckpt is not None else None)
    if ckpt is not None:
        print(f"[续训] 历史记录 {len(history)} 个 epoch，best={best.get('MPJPE')}")

    # 断点写盘器：on=主线程快照 + 后台落盘（不改变 last.pt 的任何字段）
    saver = _AsyncSaver() if args.ckpt_async == "on" else None
    if saver is not None:
        print("[断点] 异步写盘已启用：主线程只做 GPU→CPU 快照，torch.save 在后台线程与下一 epoch 重叠")

    for epoch in range(start_epoch, args.epochs):
        model.train()
        running = 0.0
        n_steps = 0
        t0 = time.time()
        for i, batch in enumerate(train_loader):
            if args.max_steps_per_epoch and i >= args.max_steps_per_epoch:
                break
            x = batch["input_2D"].to(device, non_blocking=True)
            y = batch["target_3D"].to(device, non_blocking=True)

            phi_target = None
            if args.model == "pabformer":
                ws = wrist_speed_from_2d(x)
                phi_target = pseudo_phase(ws, tau=args.tau).unsqueeze(-1)   # (B,T,1)

            # 目标以米为单位建模：使输出头只需学习 O(0.1) 量级的量，
            # 避免毫米量级下 Adam 的权重更新预算被量纲吃掉（学习动力学问题）。
            y_model = y / 1000.0
            with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                if args.model == "pabformer":
                    out, phi = model(x, return_phase=True)
                    loss, parts = criterion(out, y_model, phi, phi_target, return_parts=True)
                else:
                    out = model(x)
                    loss, parts = criterion(out, y_model, return_parts=True)

            # Jev 锚点监督：只作用于带锚点头的模型，推理时不调用决策层
            anchor_logits = getattr(model, "last_anchor_logits", None)
            need_anchor = args.anchor_weight > 0 and anchor_logits is not None
            a_lab = None
            if need_anchor or args.anchor_focus > 0:
                a_lab = _chunk_anchor_labels(batch.get("seq"), batch.get("start"),
                                             anchor_map, x.shape[1], x, args.anchor_fallback)
            if need_anchor:
                keep = a_lab >= 0
                if bool(keep.any()):
                    l_anchor = torch.nn.functional.cross_entropy(
                        anchor_logits.float()[keep], a_lab[keep])
                    loss = loss + args.anchor_weight * l_anchor
                    parts["anchor"] = float(l_anchor.detach())
            # 锚点聚焦：冲击帧附近误差最大，按 Jev 锚点给逐帧损失加权（只加增量，不改原 L1 尺度）
            if args.anchor_focus > 0 and a_lab is not None:
                T = x.shape[1]
                t = torch.arange(T, device=x.device, dtype=torch.float32)
                w = args.anchor_focus * torch.exp(
                    -(((t.unsqueeze(0) - a_lab.float().unsqueeze(1)) / 6.0) ** 2))   # (B,T)
                err = (out.float() - y_model.float()).abs().mean(dim=-1).mean(dim=-1)  # (B,T)
                valid = (a_lab >= 0).float().unsqueeze(1)                              # (B,1)
                denom = (valid.sum() * T).clamp(min=1.0)
                l_focus = (err * w * valid).sum() / denom
                loss = loss + l_focus
                parts["focus"] = float(l_focus.detach())

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()

            if ema_model is not None:
                with torch.no_grad():
                    d = args.ema_decay
                    for pe, pm in zip(ema_model.parameters(), model.parameters()):
                        pe.mul_(d).add_(pm.detach(), alpha=1.0 - d)
                    for be, bm in zip(ema_model.buffers(), model.buffers()):
                        be.copy_(bm)

            running += float(loss.detach())
            n_steps += 1

        scheduler.step()
        train_loss = running / max(1, n_steps)
        ep_time = time.time() - t0

        rec = {"epoch": epoch, "train_loss": train_loss, "lr": optimizer.param_groups[0]["lr"],
               "epoch_time_s": round(ep_time, 1)}

        if (epoch + 1) % args.eval_every == 0 or epoch == args.epochs - 1:
            eval_loader = val_loader if val_loader is not None else test_loader
            metrics = evaluate(model, eval_loader, device, args.model == "pabformer",
                               amp_dtype=amp_dt)
            rec["MPJPE_raw"] = metrics["MPJPE"]
            eval_src = model
            if ema_model is not None:
                metrics_ema = evaluate(ema_model, eval_loader, device,
                                       args.model == "pabformer", amp_dtype=amp_dt)
                rec["MPJPE_ema"] = metrics_ema["MPJPE"]
                if metrics_ema["MPJPE"] < metrics["MPJPE"]:
                    metrics = metrics_ema
                    eval_src = ema_model
            rec["val_MPJPE" if val_loader is not None else "test_MPJPE"] = metrics["MPJPE"]
            rec.update({k: v for k, v in metrics.items() if k != "per_joint_MPJPE"})
            rec["per_joint_MPJPE"] = metrics["per_joint_MPJPE"]
            if metrics["MPJPE"] < best["MPJPE"]:
                best = dict(metrics)
                best["epoch"] = epoch
                # 直接存 CPU 副本：省下 0.3 GiB 的常驻显存，也避免 torch.save 时
                # 逐个 tensor 触发 GPU→CPU 同步；best.pt 内容不变，load_state_dict
                # 支持 CPU→GPU 拷贝，最终测试照常加载
                best_state = {k: v.detach().to("cpu", copy=True)
                              for k, v in eval_src.state_dict().items()}
                _atomic_save({"model": best_state, "args": vars(args),
                              "metrics": metrics, "epoch": epoch}, out_dir / "best.pt")
                no_improve = 0
            else:
                no_improve += 1
            tag = "Val" if val_loader is not None else "Test"
            print(f"[E{epoch:03d}] loss {train_loss:.4f} | {tag} MPJPE {metrics['MPJPE']:.2f} "
                  f"| P-MPJPE {metrics['P-MPJPE']:.2f} | PCK {metrics['PCK']:.2f} "
                  f"| AUC {metrics['AUC']:.2f} | {ep_time:.0f}s", flush=True)
            if args.patience and val_loader is not None and no_improve >= args.patience:
                print(f"[早停] 验证集连续 {no_improve} 次评估无改善，停止于 epoch {epoch}",
                      flush=True)
                break
        else:
            print(f"[E{epoch:03d}] loss {train_loss:.4f} | {ep_time:.0f}s", flush=True)

        history.append(rec)
        (out_dir / "history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2))

        # 断点续训快照：每个 epoch 结束后落盘（含优化器动量，恢复后梯度更新才连续）
        # 字段与同步版逐项一致，只是 on 模式下 torch.save 挪到后台线程
        if args.save_every and ((epoch + 1) % args.save_every == 0
                                or epoch == args.epochs - 1):
            state = {
                "epoch": epoch,
                "model": model.state_dict(),
                "ema": (ema_model.state_dict() if ema_model is not None else None),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "history": history,
                "best": best,
                "no_improve": no_improve,
                "args": vars(args),
                "rng": _rng_state(),
            }
            if saver is not None:
                t_snap = time.time()
                saver.submit(_to_cpu(state), ckpt_path)
                print(f"[断点] E{epoch:03d} 快照 {time.time() - t_snap:.2f}s，落盘转后台",
                      flush=True)
            else:
                _atomic_save(state, ckpt_path)

    # 训练循环结束（正常结束 / 早停）后等最后一次快照落盘，确保 metrics.json 生成时
    # last.pt 已是最新，重启续训不会重复跑已完成的 epoch
    if saver is not None:
        saver.close()

    # 最终测试：仅在训练结束、模型已由验证集确定后评估一次（测试集不参与任何选择）
    test_metrics = None
    if val_loader is not None and best_state is not None:
        model.load_state_dict(best_state)
        test_metrics = evaluate(model, test_loader, device, args.model == "pabformer",
                                amp_dtype=amp_dt)
        print(f"[测试] MPJPE {test_metrics['MPJPE']:.2f} | P-MPJPE {test_metrics['P-MPJPE']:.2f} "
              f"| PCK {test_metrics['PCK']:.2f} | AUC {test_metrics['AUC']:.2f}", flush=True)

    reported = test_metrics if test_metrics is not None else best
    final = {
        "run_name": run_name,
        "model": args.model,
        "chunk_length": args.chunk_length,
        "seed": args.seed,
        "params_M": round(n_params / 1e6, 3),
        "protocol": (("ap3d-valid" if args.dataset == "ap3d" else f"holdout-{val_mode}")
                     if val_loader is not None else "test-select(leak)"),
        "val_size": (len(val_set) if val_loader is not None else 0),
        "best_epoch": best.get("epoch"),
        "final": {k: v for k, v in reported.items() if k != "per_joint_MPJPE"},
        "per_joint_MPJPE": reported.get("per_joint_MPJPE"),
        "val_best": ({k: v for k, v in best.items() if k != "per_joint_MPJPE"}
                     if val_loader is not None else None),
        "total_time_min": round((time.time() - t_start) / 60, 1),
        "history": history,
    }
    (out_dir / "metrics.json").write_text(json.dumps(final, ensure_ascii=False, indent=2))
    print(json.dumps(final["final"], ensure_ascii=False, indent=2))
    print(f"-> {out_dir}")


if __name__ == "__main__":
    main()
