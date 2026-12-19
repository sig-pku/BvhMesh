# ULIP-2

The files `point_encoder.py` and `ulip.py` in this directory are adapted from:

- **Upstream:** [salesforce/ULIP](https://github.com/salesforce/ULIP)
  (`models/pointbert/point_encoder.py`, `models/pointbert/dvae.py`, `models/ULIP_models.py`)
- **License:** BSD 3-Clause ([LICENSE.txt](https://github.com/salesforce/ULIP/blob/main/LICENSE.txt))
- **Papers:**
  - *ULIP-2: Towards Scalable Multimodal Pre-training For 3D Understanding*, Xue et al., CVPR 2024
  - *ULIP: Learning a Unified Representation of Language, Images, and Point Clouds for 3D Understanding*, Xue et al., CVPR 2023

## Modifications

- `pointnet2_ops`-based farthest-point sampling replaced with PyTorch3D via
  `tools/metrics/pointops.py`, shared with the Uni3D encoder. `pointnet2_ops`
  requires a CUDA build that is not part of this environment.
- `square_distance` / `knn_point` moved to `tools/metrics/pointops.py`; upstream
  ULIP and Uni3D both carry byte-identical copies taken from
  [PCT_Pytorch](https://github.com/Strawberry-Eat-Mango/PCT_Pytorch).
- Dropout, DropPath and the `qk_scale` override are replaced with `nn.Identity()`
  / fixed scaling. All are no-ops at inference, and dropping them removes the
  `timm.models.layers` import.
- Training-only members removed: `build_loss_func`, `get_loss_acc`,
  `load_model_from_ckpt`, `cal_model_parm_nums`, and the
  `models.pointbert.{logger,checkpoint}` imports.
- `ULIP2_WITH_OPENCLIP` reduced to `Ulip`, keeping only `point_encoder`,
  `pc_projection` and `encode_pc`. The text tower and tokenizer are unused.
- `PointTransformer_Colored` renamed to `PointTransformerColored` and takes
  explicit keyword arguments instead of an `EasyDict` config, dropping the
  `easydict` dependency. Submodule names are unchanged.
- Reformatted to the repository's 2-space indentation with type hints added.

Hyperparameters in `ULIP_CONFIGS` are transcribed from
`models/pointbert/ULIP_2_PointBERT_10k_colored_pointclouds.yaml`
(`trans_dim=384, depth=18, num_heads=6, group_size=32, num_group=512,
encoder_dims=256`, `npoints=10000`) and the `ULIP2_PointBERT_Colored` builder
(`pc_feat_dims=768`, `open_clip ViT-bigG-14 / laion2b_s39b_b160k`, projection to
1280 dims).

## Checkpoints

Downloaded at runtime into `pretrained_models/` (gitignored). Note the ULIP
weights are published in a Hugging Face **dataset** repo, not a model repo.

| Artifact | Source | Size |
| --- | --- | --- |
| `ULIP-2-PointBERT-10k-xyzrgb-pc-vit_g-objaverse_shapenet-pretrained.pt` | `SFXX/ulip` (dataset) | 402 MB |
| ViT-bigG-14 image tower | `laion/CLIP-ViT-bigG-14-laion2B-39B-b160k` | 10.2 GB |

## Point cloud convention

ULIP-2's own zero-shot evaluation normalizes by centroid and max L2 norm, and
fills the color channels of uncolored inputs with a constant `0.4`
(`data/dataset_3d.py`). That is identical to the Uni3D convention, so both
metrics share one sampling routine.
