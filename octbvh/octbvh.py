import torch
import torch.nn.functional as F
import trimesh
import os
import sys
from ocnn.octree import Octree, Points, key2xyz
from ocnn.nn import octree_pad
from ocnn.utils import cumsum, scatter_add
from typing import Union, List
from tqdm import tqdm
from collections import defaultdict
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from octbvh.utils import mesh_utils, bvh_utils, octree_utils, edge_utils, triangle_noise


class OctBVH(Octree):
  r''' Bottom-up Octree BVH that stores triangles only at the finest level.

  Unlike the adaptive OctBVH which stops splitting when a node contains a
  single triangle, this variant always builds the octree down to :attr:`depth`.
  Triangles are stored only at the leaf (finest) level. Node occupancy is
  determined solely by ``children[d] >= 0`` (non-empty) vs ``-1`` (empty),
  eliminating the need for a separate ``bboxes_type`` tensor.
  '''

  def __init__(self, depth, full_depth=3, batch_size=1, device='cpu',
               mode='local', bbox_quantize_depth=None,
               tri_quantize_depth=None,
               scale_mode='per_axis', bvh_depth=None, **kwargs):
    super().__init__(depth, full_depth, batch_size, device, **kwargs)
    num = self.depth + 1
    self.bboxes_min = [None] * num
    self.bboxes_max = [None] * num
    self.tri_verts = [None] * num
    self.mode = mode
    self.bbox_quantize_depth = bbox_quantize_depth
    self.tri_quantize_depth = tri_quantize_depth
    self.scale_mode = scale_mode
    self.bvh_depth = bvh_depth if bvh_depth is not None else full_depth

  def build_octree(self, vertices: torch.Tensor, triangles: torch.Tensor,
                   build_points: torch.Tensor = None):
    r''' Builds the BVH bottom-up from a triangle mesh.

    The octree structure is built by delegating to
    :meth:`ocnn.octree.Octree.build_octree` with triangle centroids as the
    point cloud.  Afterwards, triangle vertices and bounding boxes are
    aggregated onto the octree nodes.

    Args:
      vertices (torch.Tensor): Vertex positions, shape ``(V, 3)``, in ``[-1, 1]``.
      triangles (torch.Tensor): Face indices, shape ``(F, 3)``.
      build_points (torch.Tensor): Optional ``(F, 3)`` points, in ``[-1, 1)``,
        used to place triangles into octree cells instead of their centroids.
        Perturbing them jitters the sparse voxel positions while leaving the
        world-space bbox / triangle payload untouched. See
        :mod:`octbvh.utils.triangle_noise`.
    '''

    # triangle geometry
    tri_v = vertices[triangles]  # (F, 3, 3)
    tri_bboxes_min = tri_v.min(dim=1).values  # (F, 3)
    tri_bboxes_max = tri_v.max(dim=1).values  # (F, 3)
    tri_centers = tri_v.mean(dim=1)  # (F, 3)

    # build octree structure from triangle centroids (or the given points).
    # A coordinate of exactly +1 scales to 2**depth, which overflows xyz2key and
    # wraps the triangle into cell 0, so keep the points strictly inside [-1, 1).
    if build_points is None:
      build_points = tri_centers
    point_cloud = Points(triangle_noise.clamp_to_domain(build_points))
    idx = super().build_octree(point_cloud)
    counts = torch.zeros(
        self.nnum_nempty[self.depth], dtype=torch.long, device=self.device)
    counts.scatter_add_(0, idx, torch.ones_like(idx))

    # -- store BVH data at the finest layer --
    d = self.depth

    # tri_verts: store for all nnum[d] nodes, empty nodes get zero
    tri_v_flat = tri_v.reshape(-1, 9)  # (F, 9)
    tri_v_sum = scatter_add(tri_v_flat, idx, dim=0)  # (nempty_d, 9)
    avg_tri_v = (tri_v_sum / counts.unsqueeze(1))  # (nempty_d, 9)
    self.tri_verts[d] = octree_pad(avg_tri_v, self, d).reshape(-1, 3, 3)

    # bboxes: store for all nnum[d] nodes, empty nodes get zero
    expand_idx = idx.unsqueeze(-1).expand(-1, 3)
    nempty_d = self.nnum_nempty[d].item()
    bmin = torch.full((nempty_d, 3), float('inf'), device=self.device)
    bmax = torch.full_like(bmin, float('-inf'))
    bmin.scatter_reduce_(0, expand_idx, tri_bboxes_min, reduce='amin')
    bmax.scatter_reduce_(0, expand_idx, tri_bboxes_max, reduce='amax')
    self.bboxes_min[d] = octree_pad(bmin, self, d)
    self.bboxes_max[d] = octree_pad(bmax, self, d)

    # expand points[depth] from nempty-only to full nnum_d
    self.points[d] = octree_pad(self.points[d], self, d)

    tri_counts = [None] * (self.depth + 1)
    tri_counts[d] = octree_pad(
        counts.float().unsqueeze(1), self, d).squeeze(1)

    for d in range(self.depth - 1, self.full_depth - 1, -1):
      child_points = self.points[d + 1]        # (nnum[d+1], 3)
      child_counts = tri_counts[d + 1]         # (nnum[d+1],)
      nempty_mask_d1 = self.children[d + 1] >= 0

      n_nempty_parents = self.nnum_nempty[d].item()
      grouped_points = child_points.view(n_nempty_parents, 8, 3).clone()
      grouped_counts = child_counts.view(n_nempty_parents, 8).clone()
      grouped_mask = nempty_mask_d1.view(n_nempty_parents, 8)

      grouped_points[~grouped_mask] = 0.0
      grouped_counts[~grouped_mask] = 0.0

      parent_total = grouped_counts.sum(dim=1, keepdim=True).clamp(min=1)
      weighted_sum = (grouped_points * grouped_counts.unsqueeze(-1)).sum(dim=1)
      nempty_avg = weighted_sum / parent_total

      parent_has_child = grouped_mask.any(dim=1)
      nempty_avg[~parent_has_child] = 0.0
      nempty_avg = nempty_avg / 2.0

      self.points[d] = octree_pad(nempty_avg, self, d)

      tri_counts[d] = octree_pad(
          grouped_counts.sum(dim=1, keepdim=True), self, d).squeeze(1)

    # -- propagate bboxes upward from depth-1 to bvh_depth --
    for d in range(self.depth - 1, self.bvh_depth - 1, -1):
      nempty_mask_d1 = self.children[d + 1] >= 0
      child_bmin = self.bboxes_min[d + 1]  # (nnum[d+1], 3)
      child_bmax = self.bboxes_max[d + 1]

      # nnum[d+1] = nnum_nempty[d] * 8, group into (nnum_nempty[d], 8, 3)
      n_nempty_parents = self.nnum_nempty[d].item()
      grouped_bmin = child_bmin.view(n_nempty_parents, 8, 3).clone()
      grouped_bmax = child_bmax.view(n_nempty_parents, 8, 3).clone()
      grouped_mask = nempty_mask_d1.view(n_nempty_parents, 8)

      grouped_bmin[~grouped_mask] = float('inf')
      grouped_bmax[~grouped_mask] = float('-inf')

      nempty_bmin = grouped_bmin.min(dim=1).values  # (nnum_nempty[d], 3)
      nempty_bmax = grouped_bmax.max(dim=1).values

      # zero out parents with no non-empty children
      parent_has_child = grouped_mask.any(dim=1)
      nempty_bmin[~parent_has_child] = 0.0
      nempty_bmax[~parent_has_child] = 0.0

      # scatter back to full nnum[d] array
      self.bboxes_min[d] = octree_pad(nempty_bmin, self, d)
      self.bboxes_max[d] = octree_pad(nempty_bmax, self, d)

    # apply local coordinate transform if needed
    if self.mode != 'global':
      if self.bbox_quantize_depth is None and self.tri_quantize_depth is None:
        self._convert_to_local()
      else:
        self._convert_to_local_quantized()
    else:
      if self.bbox_quantize_depth is not None or self.tri_quantize_depth is not None:
        self._quantize_global()

    return idx

  def _get_scale_and_origin(self, bbox_min, bbox_max):
    r''' Computes the scale factor and origin for normalization. '''
    bbox_size = (bbox_max - bbox_min).clamp(min=1e-8)
    if self.scale_mode == 'per_axis':
      return bbox_min, bbox_size
    else:
      return (bbox_min + bbox_max) / 2.0, bbox_size.max(dim=-1, keepdim=True).values

  def _normalize(self, coords, bbox_min, bbox_max):
    r''' Normalizes *coords* relative to ``[bbox_min, bbox_max]``.
    For ``(N, V, 3)`` coords, unsqueeze *bbox_min*/*bbox_max* to ``(N, 1, 3)`` first. '''
    origin, scale = self._get_scale_and_origin(bbox_min, bbox_max)
    if self.scale_mode == 'per_axis':
      return (coords - origin) / scale * 2.0 - 1.0
    else:
      return (coords - origin) / scale * 2.0

  def _denormalize(self, local_coords, bbox_min, bbox_max):
    r''' Inverse of :meth:`_normalize`. '''
    origin, scale = self._get_scale_and_origin(bbox_min, bbox_max)
    if self.scale_mode == 'per_axis':
      return (local_coords + 1.0) / 2.0 * scale + origin
    else:
      return local_coords / 2.0 * scale + origin

  def _quantize_local_tri_verts(self, local_tri_verts):
    quantized = mesh_utils.quantize_coords(
        local_tri_verts, self.tri_quantize_depth,
        mode='floor', coord_mode='center')
    return mesh_utils.dequantize_coords(
        quantized, self.tri_quantize_depth, coord_mode='center')

  def _get_parent_bboxes(self, bboxes_min, bboxes_max, d):
    r''' Returns ``(parent_bmin, parent_bmax)`` for nodes at depth *d*. '''
    if d == self.bvh_depth:
      return (torch.full((1, 3), -1.0, device=self.device),
              torch.full((1, 3), 1.0, device=self.device))
    parent_key = self.keys[d] >> 3
    parent_idx = torch.searchsorted(self.keys[d - 1], parent_key)
    return bboxes_min[d - 1][parent_idx], bboxes_max[d - 1][parent_idx]

  def _convert_to_local(self):
    r''' Converts global bboxes and tri_verts to parent-relative local coords. '''
    global_bmin = self.bboxes_min
    global_bmax = self.bboxes_max
    local_bmin = [None] * (self.depth + 1)
    local_bmax = [None] * (self.depth + 1)
    local_tri_verts = [None] * (self.depth + 1)

    for d in range(self.depth, self.bvh_depth - 1, -1):
      # normalize tri_verts at the finest layer
      if self.tri_verts[d] is not None:
        local_tri_verts[d] = self._normalize(
            self.tri_verts[d],
            global_bmin[d].unsqueeze(1), global_bmax[d].unsqueeze(1))

      parent_bmin, parent_bmax = self._get_parent_bboxes(
          global_bmin, global_bmax, d)
      local_bmin[d] = self._normalize(
          global_bmin[d], parent_bmin, parent_bmax)
      local_bmax[d] = self._normalize(
          global_bmax[d], parent_bmin, parent_bmax)

      # zero out empty nodes
      nempty_mask = self.children[d] >= 0
      local_bmin[d][~nempty_mask] = 0.0
      local_bmax[d][~nempty_mask] = 0.0
      if local_tri_verts[d] is not None:
        local_tri_verts[d][~nempty_mask] = 0.0

    self.bboxes_min = local_bmin
    self.bboxes_max = local_bmax
    self.tri_verts = local_tri_verts

  def _convert_to_local_quantized(self):
    r''' Converts global bboxes/tri_verts to quantized local coords. '''
    global_bmin = self.bboxes_min
    global_bmax = self.bboxes_max
    local_bmin = [None] * (self.depth + 1)
    local_bmax = [None] * (self.depth + 1)
    local_tri_verts = [None] * (self.depth + 1)
    recon_bmin = [None] * (self.depth + 1)
    recon_bmax = [None] * (self.depth + 1)

    for d in range(self.bvh_depth, self.depth + 1):
      parent_bmin, parent_bmax = self._get_parent_bboxes(
          recon_bmin, recon_bmax, d)

      raw_local_min = self._normalize(
          global_bmin[d], parent_bmin, parent_bmax)
      raw_local_max = self._normalize(
          global_bmax[d], parent_bmin, parent_bmax)

      if self.bbox_quantize_depth is not None:
        q_local_min = mesh_utils.quantize_coords(
            raw_local_min, self.bbox_quantize_depth,
            mode='floor', coord_mode='boundary')
        q_local_max = mesh_utils.quantize_coords(
            raw_local_max, self.bbox_quantize_depth,
            mode='ceil', coord_mode='boundary')
        local_bmin[d] = mesh_utils.dequantize_coords(
            q_local_min, self.bbox_quantize_depth, coord_mode='boundary')
        local_bmax[d] = mesh_utils.dequantize_coords(
            q_local_max, self.bbox_quantize_depth, coord_mode='boundary')
      else:
        local_bmin[d] = raw_local_min
        local_bmax[d] = raw_local_max

      recon_bmin[d] = self._denormalize(
          local_bmin[d], parent_bmin, parent_bmax)
      recon_bmax[d] = self._denormalize(
          local_bmax[d], parent_bmin, parent_bmax)

      if self.tri_verts[d] is not None:
        local_tv = self._normalize(
            self.tri_verts[d],
            recon_bmin[d].unsqueeze(1), recon_bmax[d].unsqueeze(1))
        if self.tri_quantize_depth is not None:
          local_tri_verts[d] = self._quantize_local_tri_verts(local_tv)
        else:
          local_tri_verts[d] = local_tv

      nempty_mask = self.children[d] >= 0
      local_bmin[d][~nempty_mask] = 0.0
      local_bmax[d][~nempty_mask] = 0.0
      recon_bmin[d][~nempty_mask] = 0.0
      recon_bmax[d][~nempty_mask] = 0.0
      if local_tri_verts[d] is not None:
        local_tri_verts[d][~nempty_mask] = 0.0

    self.bboxes_min = local_bmin
    self.bboxes_max = local_bmax
    self.tri_verts = local_tri_verts

  def _quantize_global(self):
    r''' Quantizes global bboxes/tri_verts in-place. '''
    for d in range(self.bvh_depth, self.depth + 1):
      if self.bbox_quantize_depth is not None:
        q_min = mesh_utils.quantize_coords(
            self.bboxes_min[d], self.bbox_quantize_depth,
            mode='floor', coord_mode='boundary')
        q_max = mesh_utils.quantize_coords(
            self.bboxes_max[d], self.bbox_quantize_depth,
            mode='ceil', coord_mode='boundary')
        self.bboxes_min[d] = mesh_utils.dequantize_coords(
            q_min, self.bbox_quantize_depth, coord_mode='boundary')
        self.bboxes_max[d] = mesh_utils.dequantize_coords(
            q_max, self.bbox_quantize_depth, coord_mode='boundary')

      if self.tri_verts[d] is not None and self.tri_quantize_depth is not None:
        self.tri_verts[d] = self._quantize_local_tri_verts(self.tri_verts[d])

      nempty_mask = self.children[d] >= 0
      if self.bbox_quantize_depth is not None:
        self.bboxes_min[d][~nempty_mask] = 0.0
        self.bboxes_max[d][~nempty_mask] = 0.0
      if self.tri_verts[d] is not None and self.tri_quantize_depth is not None:
        self.tri_verts[d][~nempty_mask] = 0.0

  def local_to_global(self, local_bmin, local_bmax, local_tri_verts):
    r''' Converts local bboxes/tri_verts back to global coordinates. '''
    global_bmin = [None] * (self.depth + 1)
    global_bmax = [None] * (self.depth + 1)
    global_tri_verts = [None] * (self.depth + 1)

    for d in range(self.bvh_depth, self.depth + 1):
      parent_bmin, parent_bmax = self._get_parent_bboxes(
          global_bmin, global_bmax, d)

      global_bmin[d] = self._denormalize(
          local_bmin[d], parent_bmin, parent_bmax)
      global_bmax[d] = self._denormalize(
          local_bmax[d], parent_bmin, parent_bmax)

      if local_tri_verts[d] is not None:
        global_tri_verts[d] = self._denormalize(
            local_tri_verts[d],
            global_bmin[d].unsqueeze(1), global_bmax[d].unsqueeze(1))

      nempty_mask = self.children[d] >= 0
      global_bmin[d][~nempty_mask] = 0.0
      global_bmax[d][~nempty_mask] = 0.0
      if global_tri_verts[d] is not None:
        global_tri_verts[d][~nempty_mask] = 0.0

    return global_bmin, global_bmax, global_tri_verts

  # -- BVH grow (for generation) -------------------------------------------

  def bvh_grow(self, depth, split, bboxes_min, bboxes_max, tri_verts=None):
    r''' Grows the BVH at the given depth during generation.

    Args:
      depth (int): Current octree depth.
      split (torch.Tensor or None): Binary split labels. If provided,
          calls ``octree_split`` and ``octree_grow``.
      bboxes_min (torch.Tensor or None): Bounding box minimums.
      bboxes_max (torch.Tensor or None): Bounding box maximums.
      tri_verts (torch.Tensor or None): Triangle vertices (only at depth).
    '''
    if split is not None:
      label = (split > 0).long()
      self.octree_split(label, depth)
      if depth < self.depth:
        self.octree_grow(depth + 1)

    if bboxes_min is not None and bboxes_max is not None:
      self.bboxes_min[depth] = bboxes_min.detach()
      self.bboxes_max[depth] = bboxes_max.detach()
    if tri_verts is not None:
      self.tri_verts[depth] = tri_verts.reshape(-1, 3, 3).detach()

  # -- visualization -------------------------------------------------------

  def visualize_bvh(self, depth: int, save_dir: str, index: int = None):
    if self.mode == 'global':
      bmin, bmax, tri_v = self.bboxes_min, self.bboxes_max, self.tri_verts
    else:
      bmin, bmax, tri_v = self.local_to_global(
          self.bboxes_min, self.bboxes_max, self.tri_verts)

    bvh_boxes_mesh = []
    bvh_triangle_mesh = []

    if bmin[depth] is None or bmax[depth] is None:
      return
    
    nempty_mask = self.children[depth] >= 0
    bmin_d = bmin[depth][nempty_mask]
    bmax_d = bmax[depth][nempty_mask]
    if bmin_d.shape[0] > 0:
      bvh_boxes_mesh.append(bvh_utils.create_box_mesh(bmin_d, bmax_d))

    if tri_v[depth] is not None:
      tri_v_d = tri_v[depth][nempty_mask]
      if tri_v_d.shape[0] > 0:
        verts = tri_v_d.reshape(-1, 3).cpu().numpy()
        faces = torch.arange(verts.shape[0]).reshape(-1, 3).cpu().numpy()
        bvh_triangle_mesh.append(trimesh.Trimesh(
            vertices=verts, faces=faces, process=False))

    os.makedirs(save_dir, exist_ok=True)
    if bvh_boxes_mesh:
      combined_boxes = trimesh.util.concatenate(bvh_boxes_mesh)
      combined_boxes.export(os.path.join(save_dir, f"{index}.obj"))
    if bvh_triangle_mesh:
      combined_tris = trimesh.util.concatenate(bvh_triangle_mesh)
      combined_tris.export(os.path.join(save_dir, f"{index}_triangle.obj"))

  # -- device transfer -----------------------------------------------------

  def to(self, device: Union[torch.device, str], non_blocking: bool = False):
    if isinstance(device, str):
      device = torch.device(device)
    if self.device == device:
      return self

    def list_to_device(prop):
      return [p.to(device, non_blocking=non_blocking)
              if isinstance(p, torch.Tensor) else None for p in prop]

    octree = OctBVH(self.depth, self.full_depth, self.batch_size, device,
                      self.mode, bbox_quantize_depth=self.bbox_quantize_depth,
                      tri_quantize_depth=self.tri_quantize_depth,
                      scale_mode=self.scale_mode,
                      bvh_depth=self.bvh_depth)
    octree.keys = list_to_device(self.keys)
    octree.children = list_to_device(self.children)
    octree.neighs = list_to_device(self.neighs)
    octree.features = list_to_device(self.features)
    octree.normals = list_to_device(self.normals)
    octree.points = list_to_device(self.points)
    octree.bboxes_min = list_to_device(self.bboxes_min)
    octree.bboxes_max = list_to_device(self.bboxes_max)
    octree.tri_verts = list_to_device(self.tri_verts)
    octree.nnum = self.nnum.clone()
    octree.nnum_nempty = self.nnum_nempty.clone()
    octree.batch_nnum = self.batch_nnum.clone()
    octree.batch_nnum_nempty = self.batch_nnum_nempty.clone()
    return octree

  def cuda(self, non_blocking: bool = False):
    return self.to('cuda', non_blocking)

  def cpu(self):
    return self.to('cpu')


def merge_octbvhs(octrees: List['OctBVH']):
  r''' Merges a list of OctBVH into one batch. '''

  octree = OctBVH(depth=octrees[0].depth, full_depth=octrees[0].full_depth,
                    batch_size=len(octrees), device=octrees[0].device,
                    mode=octrees[0].mode,
                    bbox_quantize_depth=octrees[0].bbox_quantize_depth,
                    tri_quantize_depth=octrees[0].tri_quantize_depth,
                    scale_mode=octrees[0].scale_mode,
                    bvh_depth=octrees[0].bvh_depth)
  for i in range(1, octree.batch_size):
    condition = (octrees[i].depth == octree.depth and
                 octrees[i].full_depth == octree.full_depth and
                 octrees[i].device == octree.device and
                 octrees[i].bbox_quantize_depth == octree.bbox_quantize_depth and
                 octrees[i].tri_quantize_depth == octree.tri_quantize_depth and
                 octrees[i].bvh_depth == octree.bvh_depth)
    assert condition, 'The check of merge_octbvhs failed'

  # node num
  batch_nnum = torch.stack(
      [octrees[i].nnum for i in range(octree.batch_size)], dim=1)
  batch_nnum_nempty = torch.stack(
      [octrees[i].nnum_nempty for i in range(octree.batch_size)], dim=1)
  octree.nnum = torch.sum(batch_nnum, dim=1)
  octree.nnum_nempty = torch.sum(batch_nnum_nempty, dim=1)
  octree.batch_nnum = batch_nnum
  octree.batch_nnum_nempty = batch_nnum_nempty
  nnum_cum = cumsum(batch_nnum_nempty, dim=1, exclusive=True)

  # merge octree properties
  for d in range(octree.depth + 1):
    # key
    keys = [None] * octree.batch_size
    for i in range(octree.batch_size):
      key = octrees[i].keys[d] & ((1 << 48) - 1)
      keys[i] = key | (i << 48)
    octree.keys[d] = torch.cat(keys, dim=0)

    # children
    children = [None] * octree.batch_size
    for i in range(octree.batch_size):
      child = octrees[i].children[d].clone()
      mask = child >= 0
      child[mask] = child[mask] + nnum_cum[d, i]
      children[i] = child
    octree.children[d] = torch.cat(children, dim=0)

    # bvh properties
    for prop in ["points", "normals", "features",
                 "bboxes_min", "bboxes_max", "tri_verts"]:
      if getattr(octrees[0], prop)[d] is not None:
        props = [getattr(octrees[i], prop)[d] for i in range(octree.batch_size)]
        getattr(octree, prop)[d] = torch.cat(props, dim=0)

  return octree


def init_octbvh(depth: int, full_depth: int = 2, batch_size: int = 1,
                   device: Union[torch.device, str] = 'cpu', mode: str = 'global',
                   bbox_quantize_depth=None, tri_quantize_depth=None,
                   scale_mode: str = 'per_axis', bvh_depth=None):
  r''' Initializes an OctBVH up to :attr:`full_depth`. '''
  octree = OctBVH(depth, full_depth, batch_size, device, mode,
                    bbox_quantize_depth=bbox_quantize_depth,
                    tri_quantize_depth=tri_quantize_depth,
                    scale_mode=scale_mode,
                    bvh_depth=bvh_depth)
  for d in range(full_depth + 1):
    octree.octree_grow_full(depth=d)
  return octree


def get_input_feature(octbvh: OctBVH, batch, nempty: bool = True, feature="LBT"):
  r''' Extracts input features from the OctBVH.

  Returns two dicts:
    - ``lb_data``: local_points (3ch) + bbox (6ch) for all depths
    - ``tri_data``: tri_verts (9ch) only at the finest depth
  '''
  output = defaultdict(dict)
  depth = octbvh.depth
  full_depth = octbvh.full_depth
  bboxes = batch['bboxes']
  tri_verts = batch['tri_verts']

  def get_nempty_feature(feature, nempty_mask):
    if nempty:
      if nempty_mask.any():
        return feature[nempty_mask]
      else:
        return torch.zeros(1, feature.shape[1], device=feature.device)
    else:
      feature[~nempty_mask] = 0.0
      return feature

  for d in range(octbvh.bvh_depth, depth + 1):
    nempty_mask = octbvh.children[d] >= 0

    # local_points + bbox at all depths
    if "L" in feature:
      local_points_d = octbvh.points[d].frac() - 0.5
      output['local_points'][d] = get_nempty_feature(local_points_d, nempty_mask)

    if "B" in feature:
      output['bboxes'][d] = get_nempty_feature(bboxes[d], nempty_mask)

    # tri_verts only at depth
    if d == depth and tri_verts[d] is not None:
      if "T" in feature:
        output['tri_verts'][d] = get_nempty_feature(tri_verts[d], nempty_mask)
      if "N" in feature or "A" in feature:
        tv = octbvh.tri_verts[d]                                 # (N, 3, 3)
        cross = torch.cross(tv[:, 1] - tv[:, 0],
                            tv[:, 2] - tv[:, 0], dim=1)          # (N, 3)
        if "N" in feature:
          tri_normal_d = F.normalize(cross, dim=1)               # (N, 3)
          output['tri_normals'][d] = get_nempty_feature(
              tri_normal_d, nempty_mask)
        if "A" in feature:
          tri_area_d = 0.5 * torch.linalg.vector_norm(
              cross, dim=1, keepdim=True)                        # (N, 1)
          output['tri_areas'][d] = get_nempty_feature(
              tri_area_d, nempty_mask)


  return output


if __name__ == '__main__':
  depth = 9
  full_depth = 3
  bvh_depth = 6
  bbox_quantize_depth = 4
  tri_quantize_depth = None
  filelist = "data/Objaverse/filelist/Toys4k.txt"
  location = "data/Objaverse/%s/mesh_dumps/%s.pickle"
  save_dir = "data/Objaverse/%s/bvh_seq/%s"

  with open(filelist, 'r') as f:
    filenames = [line.strip() for line in f if line.strip()]

  for filename in tqdm(filenames):
    filename = tuple(filename.split('/'))
    mesh = mesh_utils.load_processed_mesh(
        location % filename, depth=depth, quantize_method="floor")
    output_dir = save_dir % filename
    bvh_path = os.path.join(output_dir, "bvh")
    octree_path = os.path.join(output_dir, "octree")
    mesh_path = os.path.join(output_dir, "mesh.obj")
    os.makedirs(output_dir, exist_ok=True)
    mesh.export(mesh_path)

    _, face_to_vpos = edge_utils.build_sorted_faces(mesh, device='cuda')
    F = face_to_vpos.shape[0]
    vertices = face_to_vpos.reshape(-1, 3)
    triangles = torch.arange(F * 3, dtype=torch.long, device='cuda').view(F, 3)

    octbvh = OctBVH(
        depth, full_depth, device='cuda', mode='local',
        bbox_quantize_depth=bbox_quantize_depth,
        tri_quantize_depth=tri_quantize_depth,
        bvh_depth=bvh_depth
    )
    octbvh.build_octree(vertices, triangles)

    for d in range(bvh_depth, depth + 1):
      octbvh.visualize_bvh(d, bvh_path, d)
      octree_utils.export_octree(octbvh, d, octree_path, d)

    torch.cuda.empty_cache()
