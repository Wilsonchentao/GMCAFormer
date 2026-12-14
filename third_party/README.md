# third_party

Nothing is vendored here. `src/models/mixste_ref.py` (the MixSTE baseline used for the
size-matched comparison) imports two modules from the official MixSTE release:

```
third_party/MixSTE/common/rela.py            # RectifiedLinearAttention
third_party/MixSTE/common/linearattention.py # LinearMultiheadAttention
```

Fetch them with:

```bash
bash scripts/setup_third_party.sh
```

Upstream: <https://github.com/JinluZhang1126/MixSTE> (Zhang et al., *MixSTE: Seq2seq Mixed
Spatio-Temporal Encoder for 3D Human Pose Estimation in Video*, CVPR 2022). The upstream
repository ships no licence file; its terms apply to those files.

The main model (`--model mastformer`) does not depend on them.
