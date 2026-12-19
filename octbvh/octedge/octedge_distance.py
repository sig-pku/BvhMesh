import numpy as np
import torch
import torch.nn as nn
import trimesh

from octbvh.utils import edge_utils


class OctEdgeDistance(nn.Module):
  """Distance-based edge matching model for mesh reconstruction.

  This model reconstructs meshes from face soups by matching edges based on
  vertex distances, without requiring a learned forward pass.
  """

  def __init__(self, config):
    super().__init__()
    self.edge_cfg = config.EDGE
    self._ddp_dummy = nn.Parameter(torch.zeros(1))

  def reconstruct_by_edge_matching(self, face_to_vpos, face_to_vpos_cpu=None):
    """Reconstruct mesh by matching edges based on distance scores.

    Args:
      face_to_vpos: (F, 3, 3) face vertices on GPU
      face_to_vpos_cpu: optional pre-computed CPU version to avoid redundant transfer

    Returns:
      trimesh.Trimesh: reconstructed mesh
    """
    E = face_to_vpos.shape[0] * 3

    # Get candidate pairs using the unified function
    query_pairs = edge_utils.get_query_edge_pairs(
        face_to_vpos, mode=self.edge_cfg.get('matching_method', 'window'),
        matching_size=self.edge_cfg.get('matching_size', 10))

    # Extract edge vertices: (E, 2, 3)
    edge_to_vpos = face_to_vpos[:, [[0, 1], [1, 2], [0, 2]]].reshape(-1, 2, 3)

    # Get edge features for candidate pairs: (P, 2, 3)
    edge_features_i = edge_to_vpos[query_pairs[:, 0]]
    edge_features_j = edge_to_vpos[query_pairs[:, 1]]

    # Compute distances with flip awareness using unified function
    # score_fn=None means use L2 distance
    edge_scores, should_flip = edge_utils.compute_edge_scores_with_flip(
        edge_features_i, edge_features_j, score_fn=None)

    # Filter by threshold
    mask = edge_scores < self.edge_cfg.get('distance_threshold', float('inf'))
    edge_scores = edge_scores[mask]
    should_flip = should_flip[mask]
    candidate_pairs = torch.stack([query_pairs[mask, 0], query_pairs[mask, 1]], dim=1)
    edge_matches, match_should_flip = edge_utils.match_edges_with_flip(
        edge_scores, candidate_pairs, should_flip, E, self.edge_cfg,
        face_to_vpos)

    return edge_utils.build_mesh_from_edge_matches(
        face_to_vpos.detach().cpu(), edge_matches, match_should_flip)

  def reconstruct_by_merge_vertices(self, face_to_vpos, face_to_vpos_cpu=None):
    """Reconstruct mesh by merging close vertices using PyMeshLab.

    Args:
      face_to_vpos: (F, 3, 3) face vertices on GPU
      face_to_vpos_cpu: optional pre-computed CPU version to avoid redundant transfer

    Returns:
      trimesh.Trimesh: reconstructed mesh
    """
    import pymeshlab
    if face_to_vpos_cpu is None:
      face_to_vpos_cpu = face_to_vpos.detach().cpu()
    F = face_to_vpos_cpu.shape[0]
    vertices = face_to_vpos_cpu.reshape(-1, 3).numpy().astype(np.float64)
    faces = np.arange(F * 3).reshape(F, 3).astype(np.int32)

    ms = pymeshlab.MeshSet()
    ms.add_mesh(
        pymeshlab.Mesh(vertex_matrix=vertices, face_matrix=faces), "mesh")
    ms.meshing_merge_close_vertices(
        threshold=pymeshlab.PureValue(self.edge_cfg.get('merge_threshold', 0.005)))
    ms.meshing_remove_duplicate_faces()
    ms.meshing_remove_null_faces()
    ms.meshing_remove_unreferenced_vertices()

    m = ms.current_mesh()
    return trimesh.Trimesh(
        vertices=m.vertex_matrix(), faces=m.face_matrix(), process=False)

  def reconstruct_mesh(self, face_to_vpos, face_to_vpos_cpu=None):
    """Reconstruct mesh using specified method.

    Args:
      face_to_vpos: (F, 3, 3) face vertices on GPU
      face_to_vpos_cpu: optional pre-computed CPU version to avoid redundant transfer

    Returns:
      trimesh.Trimesh: reconstructed mesh
    """
    method = self.edge_cfg.get('reconstruction', 'edge_match')
    if method == 'merge_vertices':
      return self.reconstruct_by_merge_vertices(face_to_vpos, face_to_vpos_cpu)
    if method == 'edge_match':
      return self.reconstruct_by_edge_matching(face_to_vpos, face_to_vpos_cpu)
    raise ValueError(f"Unknown reconstruction method: {method}")

  @torch.no_grad()
  def generate(self, batch):
    """Generate mesh from batch input.

    Args:
      batch: dict containing 'face_to_vpos' (F, 3, 3) tensor

    Returns:
      (mesh, metrics): trimesh.Trimesh and ``None`` (this model has no learned
      scores to evaluate against ``gt_edge_pairs``).
    """
    face_to_vpos = batch['face_to_vpos']
    face_to_vpos_cpu = face_to_vpos.detach().cpu()
    return self.reconstruct_mesh(face_to_vpos, face_to_vpos_cpu), None
