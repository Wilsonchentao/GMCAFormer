# Release notes

## 2026-12-14 — code release v1.0

Scope: source code for the reported GMCAFormer experiments, plus the evaluator protocol and the
qualitative-figure helpers. No dataset, no checkpoints, no paper source.

### Provenance

* `src/**` is **byte-identical** to the code that produced the reported runs (24/24 files verified
  by SHA-256 against the training workspace).
* `scripts/train_3dhp.py` — SHA-256
  `1306c7010480cf31ab2c2809e4f639ccd7cdb2bbb5310df28826f8cd23744399` (unchanged).
* `experiments/eval_vnext2/scripts/eval_vnext_v2.py` — unchanged copy of the vnext2 evaluator.
* Optimizer actually executed: `torch.optim.Adam(lr=1e-3, weight_decay=0)`, constructed once in
  `scripts/train_3dhp.py`. Earlier summary documents that say “AdamW” were metadata text, not the
  executed constructor; with zero weight decay the two updates coincide numerically, but the code
  path is Adam.

### Edits made for packaging (no numerical effect)

* `experiments/fig9_repro/scripts/{extract_fig9_assets.py, final_s03_fig09.py}`: the hard-coded
  workspace path `ROOT = Path("/home/.../Biomedical-transformer-skeleton")` was replaced by
  `ROOT = Path(__file__).resolve().parents[3]`, and the prediction-dump directory now defaults to
  `prediction_dumps/` instead of a private workspace path.
* Added: `README.md`, `LICENSE`, `THIRD_PARTY_NOTICES.md`, `requirements.txt`, `.gitignore`,
  `data/README.md`, `third_party/README.md`, `scripts/setup_third_party.sh`,
  `scripts/eval_test.py` (thin CLI around the shipped evaluator), this file.

### Not included

* MPI-INF-3DHP data, annotations and RGB frames (licence forbids redistribution).
* Model checkpoints (`best.pt` / `last.pt`), prediction dumps, per-run `metrics.json`.
* MixSTE reference modules (fetched by `scripts/setup_third_party.sh`).
* Manuscript, supplementary material, and internal experiment logs.
