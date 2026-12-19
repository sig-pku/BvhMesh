"""Point-cloud grouping helpers shared by the Uni3D and ULIP metric encoders.

Both upstream projects carry byte-identical copies of ``square_distance`` and
``knn_point``, which they in turn took from
https://github.com/Strawberry-Eat-Mango/PCT_Pytorch/blob/main/util.py. They live
here once so the two vendored encoders stay in sync.

Both projects also sample group centers with ``pointnet2_ops``, which needs a
CUDA build that is not available here; ``farthest_point_centers`` substitutes
PyTorch3D, which is index-0 seeded and therefore semantically equivalent.
"""

import torch

try:
  from pytorch3d.ops import sample_farthest_points
except ImportError:
  from trellis2.modules.hunyuan3d_omni.point_encoder import sample_farthest_points


def square_distance(src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
  """Squared Euclidean distance between every pair of points.

  Args:
    src: Source points, shape (B, N, C).
    dst: Target points, shape (B, M, C).

  Returns:
    Per-pair squared distance, shape (B, N, M).
  """
  b, n, _ = src.shape
  _, m, _ = dst.shape
  dist = -2 * torch.matmul(src, dst.permute(0, 2, 1))
  dist += torch.sum(src**2, -1).view(b, n, 1)
  dist += torch.sum(dst**2, -1).view(b, 1, m)
  return dist


def knn_point(nsample: int, xyz: torch.Tensor, new_xyz: torch.Tensor) -> torch.Tensor:
  """Index the ``nsample`` nearest neighbours of each query point.

  Args:
    nsample: Neighbourhood size.
    xyz: All points, shape (B, N, C).
    new_xyz: Query points, shape (B, S, C).

  Returns:
    Neighbour indices, shape (B, S, nsample).
  """
  sqrdists = square_distance(new_xyz, xyz)
  _, group_idx = torch.topk(sqrdists, nsample, dim=-1, largest=False, sorted=False)
  return group_idx


def farthest_point_centers(xyz: torch.Tensor, num_group: int) -> torch.Tensor:
  """Farthest-point-sample ``num_group`` centers from ``xyz`` (B, N, 3).

  PyTorch3D's kernel runs in fp32, so the centers are gathered from ``xyz`` by
  index to preserve the caller's dtype.
  """
  _, center_idx = sample_farthest_points(
      xyz.float(), K=num_group, random_start_point=False)
  return torch.gather(xyz, 1, center_idx.unsqueeze(-1).expand(-1, -1, 3))


def flat_neighbor_indices(
    xyz: torch.Tensor,
    center: torch.Tensor,
    group_size: int) -> torch.Tensor:
  """Flat gather indices for the kNN neighbourhood of every center.

  Returned as a 1-D index into a ``(B * N, C)`` view so a caller can gather
  several per-point attributes without recomputing the neighbour search.
  """
  batch_size, num_points, _ = xyz.shape
  idx = knn_point(group_size, xyz, center)
  assert idx.size(1) == center.shape[1]
  assert idx.size(2) == group_size
  idx_base = torch.arange(0, batch_size, device=xyz.device).view(-1, 1, 1) * num_points
  return (idx + idx_base).view(-1)
