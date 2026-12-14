# Third-party notices

This repository contains only our own code. Nothing below is redistributed with it, except where
explicitly stated.

## 1. MPI-INF-3DHP dataset (not included)

All experiments use the *MPI-INF-3DHP* test set (`TS1–TS6`) and its annotations. The data is
**not** part of this repository and must be obtained from the dataset provider.

Licence (excerpt from `mpi_inf_3dhp/license.txt`, Copyright (c) 2017 MPI for Informatics):

> Permission is hereby granted ... to use the Software for any non-commercial purpose. Methods
> and models that make use of the provided Software in any way can only be used for
> non-commercial purposes. **Publication, redistribution and (re)selling** of the software, of
> modifications, extensions, and derivatives of it, and of other software containing portions of
> the licensed Software, are not permitted.

Consequences for users of this repository:

* Research / non-commercial use only.
* Do **not** commit the dataset, extracted frames, or images derived from them.
* If you publish results obtained with this code and MPI-INF-3DHP, cite

  1. Mehta et al., *VNect: Real-time 3D Human Pose Estimation with a Single RGB Camera*,
     ACM TOG (SIGGRAPH 2017).
  2. Mehta et al., *Monocular 3D Human Pose Estimation In The Wild Using Improved CNN
     Supervision*, 3DV 2017.

## 2. MixSTE reference code (optional, fetched on demand)

`src/models/mixste_ref.py` provides the MixSTE baseline used for our size-matched comparison.
It imports two modules from the official MixSTE release (Zhang et al., CVPR 2022,
<https://github.com/JinluZhang1126/MixSTE>): `common/rela.py` and `common/linearattention.py`.
The upstream repository does not ship a licence file, therefore we **do not vendor** those files.

Run `bash scripts/setup_third_party.sh` to clone the upstream repository into
`third_party/MixSTE/`; the upstream terms apply to those files. Without them the main
`mastformer` model still builds and trains — only `--model mixste` needs them.

## 3. Python packages

Installed from PyPI, not vendored:

| Package | Licence |
|---|---|
| PyTorch | BSD-3-Clause |
| NumPy | BSD-3-Clause |
| SciPy | BSD-3-Clause |
| Matplotlib | PSF-based (Matplotlib licence) |
| h5py | BSD-3-Clause |
| einops | MIT |
| timm | Apache-2.0 |
| Pillow | HPND |
| opencv-python (optional) | Apache-2.0 |
| scikit-learn (optional, analysis scripts) | BSD-3-Clause |

## 4. Figures and manuscript

No paper figures, manuscripts or supplementary PDFs are included in this repository. The
qualitative figure helper (`experiments/fig9_repro/`) only *reads* an existing RGB directory; if
you run it you are responsible for the dataset licence of the resulting images.
