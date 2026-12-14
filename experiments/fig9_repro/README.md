# Fig. 9 reproduction helpers

These scripts export the raw data behind the qualitative figure (three MPI-INF-3DHP cases:
large improvement / near-median improvement / degradation) and render a first-draft comparison.

They are **optional**: training and evaluation do not need them.

## Inputs you must provide

1. `data/3dhp/data_test_3dhp.npz` — model input 2D, see `data/README.md`.
2. `data/raw/3dhp_official/mpi_inf_3dhp_test_set/TS1/annot_data.mat` (+ `imageSequence/` if you
   want the RGB composition).
3. `prediction_dumps/<run>_vnext2_fp32.npz` with arrays
   `pred, target, eval_mask, ann_valid, is_original, seq, start` — produced by your own
   evaluation passes (`eval_vnext2.evaluate_v2(..., dump=True)`).

`extract_fig9_assets.py` expects runs named `base90_s0`, `SE_matched_nobias90_s0`, `jb90_s0`
(plus optional `SD_frozen90_s0`, `SD_shared90_s0`, `SE_matched_graph90_s0`). Edit the `MODELS`
list for your own run names.

## Usage

```bash
python experiments/fig9_repro/scripts/extract_fig9_assets.py            # coordinates, tables, no-pixel plots
python experiments/fig9_repro/scripts/extract_fig9_assets.py --with-rgb # + local RGB composites
```

Outputs are written to `experiments/fig9_repro/GMCAFormer_Fig09_Raw_Assets_FINAL/` and, for the
RGB versions, to `experiments/fig9_repro/_LOCAL_ONLY_RGB/`.

## Licence caution

RGB frames belong to the MPI-INF-3DHP dataset and may **not** be redistributed
(`THIRD_PARTY_NOTICES.md`). The `--with-rgb` output therefore stays local: do not commit it, do
not upload it, do not send it to a third-party rendering service.
