# GMCAFormer

Reference code for **GMCAFormer** (Graph-Modulated Cross-Enhancement Attention Transformer), a
skeleton-based transformer for monocular 3D human pose estimation.

Each block runs three parallel branches — a **spatial** self-attention over joints (S-ETB), a
**temporal** self-attention over frames (T-ETB) and a **cross** branch (C-ETB) that lets the
temporal features attend to the spatial ones — and fuses them. GMCAFormer adds a
**learned bone-graph bias** `B ∈ R^{17×17}` to the spatial attention logits, initialised from
skeletal hop distance (`B₀ = −γ·max(0, hop−1)`, γ = 0.6) and then trained end-to-end. The bias is
the only architectural addition: `+1,156` parameters for 4 layers (4 × 17 × 17).

> Naming note: in this code base the model is registered as `--model mastformer` (historical
> internal id) and the paper's GMCAFormer is that entry point with `--joint-bias`.
> `pabformer` is an earlier phase-conditioned variant and is **not** the reported model.

## Results

MPI-INF-3DHP official test split: 2,875 valid annotated frames, T = 81 non-overlapping windows,
root-relative **MPJPE (mm)** averaged over 17 joints and all frames, FP32 with horizontal-flip
TTA, 90 epochs, seeds 0–4 (mean ± population SD over seeds).

| Variant | Params (trainable) | MPJPE (mm) |
|---|---|---|
| No bias (backbone) | 1,444,811 | 25.53 ± 0.52 |
| GMCAFormer-Full (learned bias) | 1,445,967 (1,444,811 + 1,156) | **23.61 ± 0.51** |
| GMCAFormer-Frozen (fixed hop bias) | 1,444,811 (+1,156 buffer) | 23.45 ± 0.51 |
| GMCAFormer-Shared (4 × 9 per-hop scalars) | 1,444,847 (+36) | 23.37 ± 0.49 |
| Zero-initialised bias | 1,445,967 | 25.60 ± 0.55 |
| Gaussian-random bias (σ = 0.02) | 1,445,967 | 26.03 ± 0.55 |
| Value-shuffled bias (fixed, scrambled) | 1,444,811 (+1,156 buffer) | 25.46 ± 0.62 |
| MixSTE backbone, matched size (dim 152, 5 seeds) | 1,508,755 | 25.69 ± 0.12 |
| MixSTE backbone + same graph bias (3 seeds) | 1,508,755 + 1,156 | 27.11 ± 0.29 |

Two things we ask readers to keep in mind:

* **Full / Frozen / Shared are statistically indistinguishable** in our runs (paired 95 % CIs
  cross zero). The claim we support is *"a structurally initialised bone-graph bias is better than
  no bias, zero-init or random-init"*, **not** that one parameterisation beats another.
* The **graph bias did not help on the MixSTE backbone** (+1.42 mm on average, worse on 3/3 seeds).
  We do not claim that a learned graph bias transfers to arbitrary backbones.

## Repository layout

```
src/
  models/        pabformer.py (block stack / model factory), blocks.py (S/T/C-ETB, EMA attention,
                 learned bias), loss.py, bands.py, smk.py, mixste_ref.py (MixSTE baseline)
  data/          three_dhp.py (MPI-INF-3DHP loader + windowing), joint_protocol.py (17-joint
                 protocol), h36m.py, athletepose3d.py, sportspose.py, ap3d.py
  eval/          metrics.py (MPJPE, P-MPJPE, PCK, AUC)
  clinical/, theory/, jev/    auxiliary modules used by optional analyses
scripts/
  train_3dhp.py              training / evaluation entry point
  verify_joint_protocol.py   self-check of the 17-joint protocol and skeleton graph
  make_oracle_2d.py          builds the noise-free 2D input probe (--two-d oracle2d)
  setup_third_party.sh       fetches the optional MixSTE reference files
experiments/
  eval_vnext2/scripts/eval_vnext_v2.py   the exact evaluator used for the reported numbers
  fig9_repro/scripts/                    helpers for the qualitative figure / per-case export
docs/REPRODUCE.md
```

## Installation

Python 3.10 is what we used.

```bash
python -m venv .venv && source .venv/bin/activate
# CUDA 12.1 build of PyTorch (as used for the paper)
pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

The MixSTE baseline (`--model mixste`) additionally needs two files from the official MixSTE
release; they are **not** vendored here:

```bash
bash scripts/setup_third_party.sh      # git clone into third_party/MixSTE
```

The main model does not need them.

## Data

The dataset is **not** redistributed with this repository. MPI-INF-3DHP is licensed for
non-commercial research use only and its licence forbids redistribution of the data or of
derived copies — see `THIRD_PARTY_NOTICES.md`.

Expected layout (the loader's `--data-root` defaults to `data/3dhp`):

```
data/3dhp/data_train_3dhp.npz      # {"data": {subject: {"poses_3d", "poses_2d", "valid_frame"}}}
data/3dhp/data_test_3dhp.npz
data/3dhp/oracle2d.npz             # optional, produced by scripts/make_oracle_2d.py
data/raw/3dhp_official/mpi_inf_3dhp_test_set/TS1..TS6/{annot_data.mat,imageSequence/*.jpg}
```

See `data/README.md` for the field semantics and where to obtain the official archives.

## Training

```bash
python scripts/train_3dhp.py \
  --model mastformer --dataset 3dhp \
  --chunk-length 81 --depth 4 --num-heads 8 --embed-dim-ratio 96 --fusion cross \
  --epochs 90 --batch-size 64 --lr 1e-3 --weight-decay 0 \
  --warmup-epochs 3 --schedule cosine \
  --joint-alpha 0.35 --burst-alpha 1.0 --lambda-s 0.5 --lambda-v 0.5 --lambda-phi 0.1 \
  --joint-bias --seed 0 --run-name gmcaformer_full_s0
```

* Drop `--joint-bias` for the backbone baseline. The protocol (loss weights, schedule, epochs,
  seeds) is identical across every row of the results table.
* Optimizer: a single `torch.optim.Adam`, `lr = 1e-3`, `weight_decay = 0`
  (`scripts/train_3dhp.py`, `optimizer = torch.optim.Adam(...)`). With zero weight decay the Adam
  and AdamW updates coincide, but **Adam is what the code executes**.
* `--lambda-phi 0.1` is only consumed by the phase-conditioned `pabformer*` models; for
  `mastformer` there is no phase head, so the term is a no-op. Likewise `anchor_weight` only
  affects `japaformer`.
* Runs write `results/<dataset>/<run-name>/{best.pt,last.pt,metrics.json,config.json}`.
  Training is resumable (`--resume auto`).

Outputs of one run on a single 22 GB GPU: `best.pt` (model + args + metrics) and `last.pt`
(model + optimizer + scheduler + AMP scaler + EMA + history).

## Evaluation

The reported numbers come from the dedicated evaluator
`experiments/eval_vnext2/scripts/eval_vnext_v2.py` (protocol `P-3dhp81-fp32-flipTTA-vnext2`:
non-overlapping T = 81 windows, three disjoint position classes — original-annotated /
original-unannotated / padding — root-relative MPJPE, FP32 + flip TTA). It is a library;
`scripts/eval_test.py` is a thin CLI around it that rebuilds the architecture from the `args`
snapshot stored in the checkpoint:

```bash
python scripts/eval_test.py --ckpt results/3dhp/gmcaformer_full_s0/best.pt
#   add --no-flip to disable flip TTA, --fp16 for fp16 autocast,
#       --dump preds.npz to keep per-window predictions, --max-batches N for a quick check
```

`src/eval/metrics.py` is the frozen metric implementation shared by training-time validation.

## Reproducibility notes

* Seeds 0–4; every configuration in the table was trained with the same budget and loss. The
  3-seed MixSTE rows are marked as such.
* Windows are non-overlapping, so each original frame contributes exactly once; padded positions
  are excluded from every metric.
* Coordinates are in millimetres, root-relative to the pelvis (joint index 0); no Procrustes,
  scale or rotation fitting is applied anywhere in the reported metrics.
* Exact source of the reported runs: `scripts/train_3dhp.py`, SHA-256
  `1306c7010480cf31ab2c2809e4f639ccd7cdb2bbb5310df28826f8cd23744399`. If you edit that file, the
  results are no longer bit-for-bit traceable to this release.
* `RELEASE_NOTES.md` records the only edits made while packaging (path portability in two
  visualisation helpers; `src/` is byte-identical to the run-time code).

## Licence

Code: MIT (see `LICENSE`). Third-party components and the dataset keep their own terms
(`THIRD_PARTY_NOTICES.md`). The MPI-INF-3DHP licence requires citing VNect (SIGGRAPH'17) and
Mehta et al. (3DV'17) in any publication that uses the data.
