#!/usr/bin/env python3
"""Evaluate a checkpoint on the MPI-INF-3DHP test split with the vnext2 protocol.

Thin CLI around `experiments/eval_vnext2/scripts/eval_vnext_v2.py`: the model is rebuilt from the
`args` snapshot stored in the checkpoint, so the architecture always matches the weights.

Protocol (frozen): T = 81 non-overlapping windows, three disjoint position classes, root-relative
MPJPE / P-MPJPE / PCK@150 / AUC, FP32 + horizontal-flip TTA.

    python scripts/eval_test.py --ckpt results/3dhp/gmcaformer_full_s0/best.pt
    python scripts/eval_test.py --ckpt ... --no-flip --dump /tmp/pred.npz
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments/eval_vnext2/scripts"))

from src.data.three_dhp import build_dataloaders  # noqa: E402
from src.models.pabformer import build_model  # noqa: E402
from eval_vnext_v2 import (evaluate_v2, load_sequence_lengths,  # noqa: E402
                           protocol_lock)


def model_from_ckpt(ck: dict, num_frames: int):
    a = ck["args"]
    g = a.get if isinstance(a, dict) else (lambda k, d=None: getattr(a, k, d))
    bias_gamma = g("bias_gamma", 0.6)
    if g("hard_mask", False):
        bias_gamma = float("inf")
    return build_model(
        g("model", "mastformer"),
        num_frames=num_frames,
        depth=g("depth", 4),
        embed_dim=g("embed_dim_ratio", 96),
        num_heads=g("num_heads", 8),
        ema_k=g("ema_k", 0.75),
        ema_g=g("ema_g", 1.5),
        use_ema=not g("no_ema", False),
        conv_enabled=not g("no_conv", False),
        fusion=g("fusion", "cross"),
        use_film=not g("no_film", False),
        band_gate=not g("no_band_gate", False),
        freq_match=not g("no_freq_match", False),
        distal_enhance=g("distal_enhance", False),
        phase_tau=g("tau", 6.0),
        no_adaptive=g("no_adaptive", False),
        const_kappa=g("const_kappa", False),
        per_joint_kappa=g("per_joint_kappa", False),
        scalar_kappa=g("scalar_kappa", False),
        joint_bias=g("joint_bias", False),
        bias_mode=g("bias_mode", "topo"),
        bias_gamma=bias_gamma,
        bias_scale=g("bias_scale", 0.02),
        vel_input=g("vel_input", False),
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", required=True, type=Path)
    ap.add_argument("--data-root", default=str(ROOT / "data" / "3dhp"))
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda")
    ap.add_argument("--no-flip", action="store_true", help="disable flip TTA")
    ap.add_argument("--fp16", action="store_true", help="fp16 autocast instead of FP32")
    ap.add_argument("--max-batches", type=int, default=0, help="debug: only first N batches")
    ap.add_argument("--dump", type=Path, default=None, help="save per-window predictions (.npz)")
    ap.add_argument("--out", type=Path, default=None, help="save the summary as JSON")
    args = ap.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    a = ck["args"]
    num_frames = (a.get("chunk_length", 81) if isinstance(a, dict)
                  else getattr(a, "chunk_length", 81))
    model = model_from_ckpt(ck, num_frames)
    sd = {k.replace("_orig_mod.", ""): v for k, v in ck["model"].items()}
    model.load_state_dict(sd)
    model.to(device).eval()

    _train, test_loader, _train_set, test_set = build_dataloaders(
        args.data_root, chunk_length=num_frames, batch_size=args.batch_size,
        test_batch_size=args.batch_size, num_workers=args.num_workers)
    loader = (itertools.islice(test_loader, args.max_batches)
              if args.max_batches else test_loader)
    seq_lengths = load_sequence_lengths(args.data_root, "3dhp")

    res, dmp = evaluate_v2(model, loader, device, seq_lengths,
                           flip_tta=not args.no_flip, fp32=not args.fp16,
                           dump=args.dump is not None)
    out = {
        "ckpt": str(args.ckpt),
        "run_name": (a.get("run_name") if isinstance(a, dict) else getattr(a, "run_name", None)),
        "windows": len(test_set),
        "flip_tta": not args.no_flip,
        "fp32": not args.fp16,
        "device": str(device),
        "metrics": res,
        "protocol": {k: protocol_lock()[k] for k in
                     ("protocol_id", "evaluator_version", "masks", "metrics", "tolerances")},
    }
    if args.max_batches:
        out["note"] = f"partial run: first {args.max_batches} batches only"
    if args.dump is not None and dmp is not None:
        import numpy as np  # noqa: PLC0415

        np.savez_compressed(args.dump, **dmp)
        out["dump"] = str(args.dump)
    text = json.dumps(out, ensure_ascii=False, indent=2)
    if args.out is not None:
        args.out.write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
