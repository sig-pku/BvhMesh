"""Triangle-anchored sampling used to perturb OctBVH sparse-voxel positions.

:class:`~octbvh.octbvh.OctBVH` builds its octree from triangle centroids, so the
depth-``bvh_depth`` sparse voxel set is a deterministic function of those
centroids.  To inject position noise into the sparse structure -- while keeping
the world-space bbox / triangle payload untouched -- we replace each centroid by
a random sample drawn from a triangle-anchored distribution.

The distribution is anisotropic by construction: the in-plane extent comes from
the triangle's own second moment, so a sliver perturbs mostly along its long
axis while a near-equilateral triangle perturbs isotropically.  The out-of-plane
extent is a free knob because a triangle has no intrinsic thickness.

Calibration on ObjaverseXL assets: the mean in-plane radius is about
2.6 voxel edges at 64^3 and the median long/short axis ratio is 3.4, so the
useful range of :attr:`alpha` is roughly ``[0.05, 0.6]``, *not* O(1).
``alpha=0.25`` reproduces the voxel error of a well-trained SS flow.
"""

from typing import Optional, Tuple

import torch

# xyz2key wraps a coordinate of exactly +1.0 around to cell 0, so the upper
# bound has to stay strictly below 1. See _COORD_EPS usage in clamp_to_domain.
_COORD_EPS = 1e-6


def triangle_frames(
    tri_v: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  r''' Returns the per-triangle PCA frame of the three vertices.

  Args:
    tri_v (torch.Tensor): Triangle vertices, shape ``(F, 3, 3)``.

  Returns:
    ``(centroid, radii, axes)`` with shapes ``(F, 3)``, ``(F, 3)`` and
    ``(F, 3, 3)``.  The columns of *axes* are ordered
    ``[normal, short in-plane, long in-plane]`` and *radii* holds the standard
    deviations of the vertices along them, so ``radii[:, 0]`` is numerically
    zero for a planar triangle.
  '''
  centroid = tri_v.mean(dim=1)
  centered = tri_v - centroid.unsqueeze(1)
  cov = centered.transpose(1, 2) @ centered / 3.0
  eigvals, eigvecs = torch.linalg.eigh(cov)  # ascending eigenvalues
  return centroid, eigvals.clamp(min=0.0).sqrt(), eigvecs


def clamp_to_domain(points: torch.Tensor) -> torch.Tensor:
  r''' Clamps coordinates into the half-open octree domain ``[-1, 1)``.

  The upper bound must be strictly below ``1``: ocnn scales a point by
  ``(p + 1) * 2 ** (depth - 1)``, so ``p == 1.0`` yields index ``2 ** depth``,
  which overflows :func:`ocnn.octree.xyz2key` and silently wraps to cell 0 --
  i.e. the triangle teleports to the opposite corner of the volume.
  '''
  return points.clamp(-1.0, 1.0 - _COORD_EPS)


def sample_triangle_points(tri_v: torch.Tensor, mode: str, alpha: float,
                           beta: float = 0.0,
                           generator: Optional[torch.Generator] = None
                           ) -> torch.Tensor:
  r''' Draws one point per triangle from a triangle-anchored distribution.

  Args:
    tri_v (torch.Tensor): Triangle vertices, shape ``(F, 3, 3)``, in ``[-1, 1]``.
    mode (str): ``gauss`` (anisotropic normal in the PCA frame), ``uniform``
      (uniform inside the anisotropic ellipse, variance-matched to ``gauss`` so
      *alpha* means the same in both) or ``bary`` (uniform barycentric inside
      the triangle, shrunk toward the centroid).
    alpha (float): In-plane magnitude. For ``gauss`` / ``uniform`` it scales the
      PCA radii; for ``bary`` it is the lerp factor from the centroid (0) to a
      uniform point on the triangle (1).
    beta (float): Out-of-plane magnitude, in units of the mean in-plane radius.
    generator (torch.Generator): Optional RNG for reproducibility.

  Returns:
    torch.Tensor: Sampled points, shape ``(F, 3)``. Not clamped -- callers that
    feed these to ``build_octree`` must pass them through
    :func:`clamp_to_domain` first.
  '''
  centroid, radii, axes = triangle_frames(tri_v)
  normal = axes[:, :, 0]
  num_faces = tri_v.shape[0]

  def rand(shape: tuple, dist: str) -> torch.Tensor:
    if dist == 'normal':
      return torch.randn(shape, generator=generator)
    return torch.rand(shape, generator=generator)

  if mode == 'bary':
    # Uniform barycentric sampling via the reflected-square map.
    uv = rand((num_faces, 2), 'uniform')
    fold = uv.sum(dim=1, keepdim=True) > 1.0
    uv = torch.where(fold, 1.0 - uv.flip(1), uv)
    weights = torch.cat([1.0 - uv.sum(dim=1, keepdim=True), uv], dim=1)
    surface = (weights.unsqueeze(-1) * tri_v).sum(dim=1)
    offset = alpha * (surface - centroid)
  else:
    if mode == 'gauss':
      coeff = rand((num_faces, 2), 'normal')
    elif mode == 'uniform':
      angle = rand((num_faces,), 'uniform') * (2.0 * torch.pi)
      radius = rand((num_faces,), 'uniform').sqrt() * 2.0
      coeff = torch.stack([radius * angle.cos(), radius * angle.sin()], dim=1)
    else:
      raise ValueError(f'Invalid mode: {mode}')
    # (F, 2) coefficients in the in-plane basis -> (F, 3) world offset
    offset = alpha * ((coeff * radii[:, 1:]).unsqueeze(-1) *
                      axes[:, :, 1:].transpose(1, 2)).sum(dim=1)

  if beta != 0.0:
    ref_radius = radii[:, 1:].square().mean(dim=1).sqrt()
    if mode == 'uniform':
      normal_coeff = rand((num_faces,), 'uniform') * 2.0 - 1.0
    else:
      normal_coeff = rand((num_faces,), 'normal')
    offset = offset + (beta * ref_radius * normal_coeff).unsqueeze(-1) * normal

  return centroid + offset


def sample_build_points(tri_v: torch.Tensor, mode: str,
                        alpha_range: Tuple[float, float], beta: float = 0.0,
                        generator: Optional[torch.Generator] = None
                        ) -> torch.Tensor:
  r''' Samples octree building points with a per-call random magnitude.

  *alpha* is drawn once per call from ``alpha_range`` -- i.e. once per sample,
  since transforms run per sample -- so a single checkpoint sees the whole noise
  sweep. This mirrors ``noise_std_range`` in
  :mod:`octbvh.datasets.octedge_bvh`.
  '''
  low, high = alpha_range
  alpha = torch.empty(1).uniform_(low, high, generator=generator).item()
  points = sample_triangle_points(tri_v, mode, alpha, beta, generator)
  return clamp_to_domain(points)
