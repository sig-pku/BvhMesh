"""Shared inference helpers for trained BVHVAE models.

These utilities back the three latent->mesh entry points (dataset_toolkits/
decode_latent.py, dataset_toolkits/encode_latent.py, trellis/datasets/
structured_latent.py) so they don't each re-implement config parsing,
checkpoint loading, and the latent decode pipeline.
"""

import os
from typing import Tuple

import torch
import trimesh
from ocnn.octree import Points, xyz2key
from yacs.config import CfgNode

from octbvh.octbvh import OctBVH
from octbvh.utils import edge_utils


def load_config(config_path: str) -> CfgNode:
  cfg = CfgNode(init_dict={})
  cfg.set_new_allowed(True)
  cfg.merge_from_file(config_path)
  return cfg


def load_vae(cfg: CfgNode, ckpt_path: str,
             device='cuda', strict: bool = True
             ) -> 'torch.nn.Module':
  """Build a BVHVAE from a parsed cfg and load weights.

  Args:
    cfg: parsed CfgNode (with MODEL.name, MODEL.VAE, etc.).
    ckpt_path: explicit path to the ``.pth`` checkpoint file.
    device: torch device (or string) to move the model onto.
    strict: passed through to ``load_state_dict``.
  """
  from octbvh.vae.vae_transformer import BVHVAE

  device = torch.device(device) if not isinstance(device, torch.device) else device
  name = cfg.MODEL.name
  if name == 'bvhvae_transformer':
    model = BVHVAE(cfg.MODEL)
  else:
    raise ValueError(f'Unknown model name: {name}')
  model = model.to(device).eval()

  checkpoint = torch.load(ckpt_path, map_location=device)
  if isinstance(checkpoint, dict) and 'model_dict' in checkpoint:
    state_dict = checkpoint['model_dict']
  elif isinstance(checkpoint, dict) and 'model' in checkpoint:
    state_dict = checkpoint['model']
  else:
    state_dict = checkpoint
  model.load_state_dict(state_dict, strict=strict)
  return model


def load_vae_from_logdir(model_dir: str, ckpt: str,
                         device='cuda', strict: bool = True
                         ) -> Tuple['torch.nn.Module', CfgNode]:
  """Build a BVHVAE model and load weights from a training logdir.

  Args:
    model_dir: directory containing ``all_configs.yaml`` (and optionally a
      ``checkpoints/`` subdir).
    ckpt: checkpoint name without ``.pth``. Resolved as
      ``<model_dir>/<ckpt>.pth`` first, then ``<model_dir>/checkpoints/
      <ckpt>.pth``.
    device: torch device (or string) to move the model onto.
    strict: passed through to ``load_state_dict``.

  Returns:
    (model, cfg) — the model is already ``.to(device).eval()``.
  """
  cfg = load_config(os.path.join(model_dir, 'all_configs.yaml'))
  ckpt_path = os.path.join(model_dir, f'{ckpt}.pth')
  if not os.path.exists(ckpt_path):
    ckpt_path = os.path.join(model_dir, 'checkpoints', f'{ckpt}.pth')
  return load_vae(cfg, ckpt_path, device=device, strict=strict), cfg


def build_code_octbvh(coords: torch.Tensor, cfg: CfgNode,
                      device: torch.device) -> OctBVH:
  """Build OctBVH skeleton from sorted nempty coords at code_depth."""
  model_cfg = cfg.MODEL
  data_cfg = cfg.DATA.test
  code_depth = model_cfg.VAE.code_depth

  # Octree coord i at depth d -> cell center (i + 0.5) / 2^d -> [-1, 1].
  points = (coords.float() + 0.5) / (2 ** code_depth) * 2.0 - 1.0

  octbvh = OctBVH(
      model_cfg.depth, model_cfg.full_depth, device=device,
      mode=data_cfg.bvh_mode,
      bbox_quantize_depth=data_cfg.bbox_quantize_depth,
      tri_quantize_depth=data_cfg.tri_quantize_depth,
      bvh_depth=model_cfg.bvh_depth)
  super(OctBVH, octbvh).build_octree(Points(points))
  octbvh.construct_all_neigh()
  return octbvh


def build_triangle_soup(octbvh: OctBVH):
  """Extract triangle soup mesh from a decoded OctBVH."""
  bmin, bmax, tri_verts = octbvh.local_to_global(
      octbvh.bboxes_min, octbvh.bboxes_max, octbvh.tri_verts)
  nempty_mask = octbvh.children[octbvh.depth] >= 0
  face_to_vpos = torch.clamp(tri_verts[octbvh.depth][nempty_mask], -1.0, 1.0)
  face_to_vpos, _ = edge_utils.sort_vertices_by_xyz(face_to_vpos)
  vertices = face_to_vpos.reshape(-1, 3).detach().cpu().numpy()
  faces = torch.arange(face_to_vpos.shape[0] * 3).reshape(-1, 3).cpu().numpy()
  return face_to_vpos, trimesh.Trimesh(
      vertices=vertices, faces=faces, process=False)


def load_octedge(config_path: str, device='cuda', ckpt: str = None
                 ) -> Tuple['torch.nn.Module', CfgNode]:
  """Build an OctEdge model from a config and load its weights.

  Args:
    config_path: YAML config, either ``configs/octedge*.yaml`` or a training
      run's ``all_configs.yaml``.
    device: torch device (or string) to move the model onto.
    ckpt: explicit checkpoint path. Defaults to ``<SOLVER.logdir>/best_model.pth``,
      which is how the config points at its own training run.
  """
  from octbvh.octedge import OctEdgeBVH, OctEdgeDistance

  cfg = load_config(config_path)
  if cfg.MODEL.name == 'octedge_distance':
    return OctEdgeDistance(cfg.MODEL).to(device).eval(), cfg
  if cfg.MODEL.name != 'octedge_bvh':
    raise ValueError(f'Unsupported OctEdge model: {cfg.MODEL.name}')

  model = OctEdgeBVH(cfg.MODEL)
  ckpt = ckpt or os.path.join(cfg.SOLVER.logdir, 'best_model.pth')
  model.load_state_dict(torch.load(ckpt, map_location='cpu', weights_only=True))
  return model.to(device).eval(), cfg


@torch.no_grad()
def octedge_stitch_mesh(model, cfg: CfgNode, face_to_vpos: torch.Tensor,
                        device: torch.device):
  """Stitch a triangle soup into a mesh with a trained OctEdgeBVH.

  ``face_to_vpos`` is (F, 3, 3) with per-face vertices already in the XYZ order
  the model was trained on; the OctBVH and vertex octree it needs are rebuilt
  here exactly as the dataset transform does.
  """
  from octbvh.datasets.octedge_bvh import TransformShape

  transform = TransformShape(cfg.DATA.test)
  face_to_vpos_cpu = face_to_vpos.detach().cpu()
  octbvh, face_to_node = transform.build_face_octbvh(face_to_vpos_cpu)
  octree_vertex, vertex_to_node = transform.build_vertex_octree(face_to_vpos_cpu)
  octbvh.construct_all_neigh()
  octree_vertex.construct_all_neigh()

  octbvh = octbvh.to(device)
  batch = {
      'face_to_vpos': face_to_vpos.to(device),
      'face_to_node': face_to_node.to(device),
      'octbvh': octbvh,
      'octree_vertex': octree_vertex.to(device),
      'vertex_to_node': vertex_to_node.to(device),
      'bboxes': {},
      'tri_verts': {},
  }
  for d in range(octbvh.bvh_depth, octbvh.depth + 1):
    batch['bboxes'][d] = torch.cat(
        [octbvh.bboxes_min[d], octbvh.bboxes_max[d]], dim=1)
    tri_verts = octbvh.tri_verts[d]
    batch['tri_verts'][d] = (
        tri_verts.reshape(-1, 9) if tri_verts is not None else None)

  mesh, metrics = model.generate(batch)
  return mesh, metrics


def sort_latent_by_key(feats: torch.Tensor, coords: torch.Tensor,
                      code_depth: int) -> Tuple[torch.Tensor, torch.Tensor]:
  """Sort (feats, coords) at code_depth by ocnn shuffled xyz key."""
  keys = xyz2key(coords[:, 0], coords[:, 1], coords[:, 2], depth=code_depth)
  sort_idx = torch.argsort(keys, stable=True)
  return feats[sort_idx], coords[sort_idx]


@torch.no_grad()
def latent_to_mesh(model, cfg: CfgNode, feats: torch.Tensor,
                   coords: torch.Tensor, device: torch.device,
                   sort: bool = True):
  """Decode a single sample's (feats, coords) into a mesh.

  Args:
    model: a loaded BVHVAE.
    cfg: training cfg (CfgNode) — supplies code_depth and OctBVH parameters.
    feats: (N, C) latent feats at code_depth.
    coords: (N, 3) integer octree coords at code_depth.
    device: torch device for decoding.
    sort: whether to sort by shuffled xyz key first (set False if the caller
      already pre-sorted).

  Returns:
    (mesh, triangle_soup, octbvh_out)
  """
  feats = feats.to(device)
  coords = coords.to(device).long()
  if sort:
    feats, coords = sort_latent_by_key(feats, coords, cfg.MODEL.VAE.code_depth)
  octbvh = build_code_octbvh(coords, cfg, device)
  return model.decode_to_mesh(feats, octbvh)
