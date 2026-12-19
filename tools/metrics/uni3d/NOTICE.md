# Uni3D

The files `point_encoder.py` and `uni3d.py` in this directory are adapted from:

- **Upstream:** [baaivision/Uni3D](https://github.com/baaivision/Uni3D) (`models/point_encoder.py`, `models/uni3d.py`)
- **License:** Apache License 2.0
- **Paper:** *Uni3D: Exploring Unified 3D Representation at Scale*, Zhou et al., ICLR 2024

## Modifications

- `pointnet2_ops.furthest_point_sample` / `gather_operation` replaced with
  `pytorch3d.ops.sample_farthest_points(..., random_start_point=False)`, which is
  index-0 seeded and therefore semantically equivalent. `pointnet2_ops` requires a
  CUDA build that is not part of this environment, and PyTorch3D is already a
  dependency (see `trellis2/modules/hunyuan3d_omni/point_encoder.py`).
- `square_distance` / `knn_point` moved to `tools/metrics/pointops.py`; upstream
  Uni3D and ULIP both carry byte-identical copies taken from
  [PCT_Pytorch](https://github.com/Strawberry-Eat-Mango/PCT_Pytorch).
- `PatchDropout` removed. It is a training-time augmentation and is configured to
  `nn.Identity()` at inference in the upstream code path as well.
- `PointcloudEncoder.__init__` takes explicit keyword arguments instead of an
  `argparse.Namespace`, dropping the unused `easydict` import.
- Training-only pieces of `Uni3D` (loss wiring, `forward`, `logit_scale`) removed;
  only `encode_pc` is retained.
- Reformatted to the repository's 2-space indentation with type hints added.

The module hierarchy is otherwise unchanged so the official `point_encoder.*`
weights from `BAAI/Uni3D` load without conversion.

## Checkpoints

Downloaded at runtime into `pretrained_models/` (gitignored):

| Artifact | Source | Size |
| --- | --- | --- |
| `modelzoo/uni3d-g/model.pt` | `BAAI/Uni3D` | 2.03 GB |
| EVA-CLIP image tower | `timm/eva02_enormous_patch14_plus_clip_224.laion2b_s9b_b144k` | ~5 GB |
