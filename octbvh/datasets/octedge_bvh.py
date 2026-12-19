import warnings

import ocnn
import torch
import thsolver
from ocnn.octree import Octree, Points
from ocnn.utils import cumsum

from octbvh.octbvh import OctBVH, merge_octbvhs
from octbvh.utils import mesh_utils, edge_utils


class TransformShape:
  """Build OctBVH from face soup so each face becomes a leaf-level node."""

  def __init__(self, flags):
    self.flags = flags
    self.depth = flags.depth
    self.full_depth = flags.full_depth
    self.bvh_depth = flags.get('bvh_depth', flags.full_depth)
    self.bvh_mode = flags.get('bvh_mode', 'local')
    self.num_edge_samples = flags.get('num_edge_samples', 100000)
    self.noise_std = flags.get('noise_std', 0.0)
    # When set, each sample draws its own sigma from this [min, max] range, which
    # keeps a single checkpoint usable across the whole noise sweep.
    self.noise_std_range = flags.get('noise_std_range', None)
    self.nempty = flags.get('nempty', False)
    self.negative_mode = flags.get('negative_mode', 'knn')
    self.negative_size = flags.get('negative_size', 20)

  def build_edge_scores(self, face_to_vpos_noisy, gt_edge_pairs, uid):
    E = face_to_vpos_noisy.shape[0] * 3

    # Boundary edges are their own partner, and candidate generation never emits
    # a self-pair, so sampling them as positives would only teach a case that
    # cannot occur at inference time.
    has_partner = torch.nonzero(
        gt_edge_pairs[:, 1] != torch.arange(E), as_tuple=True)[0]
    if has_partner.shape[0] > 0:
      src_pos_eid = has_partner[torch.randint(
          0, has_partner.shape[0], (self.num_edge_samples,))]
      tgt_pos_eid = gt_edge_pairs[src_pos_eid, 1]
    else:
      warnings.warn(
          f'{uid}: every edge is a boundary edge (F={face_to_vpos_noisy.shape[0]}, '
          f'E={E}), so no positive edge pair exists. Sampling negatives only.')
      src_pos_eid = torch.empty(0, dtype=torch.int64)
      tgt_pos_eid = torch.empty(0, dtype=torch.int64)

    if self.negative_mode in ('window', 'knn'):
      cand_pairs = edge_utils.get_query_edge_pairs(
          face_to_vpos_noisy, mode=self.negative_mode,
          matching_size=self.negative_size)
      if cand_pairs.shape[0] > 0:
        neg_idx = torch.randint(
            0, cand_pairs.shape[0], (self.num_edge_samples,))
        src_neg_eid = cand_pairs[neg_idx, 0]
        tgt_neg_eid = cand_pairs[neg_idx, 1]
      else:
        src_neg_eid = torch.randint(0, E, (self.num_edge_samples,))
        tgt_neg_eid = torch.randint(0, E, (self.num_edge_samples,))
    elif self.negative_mode == 'random':
      src_neg_eid = torch.randint(0, E, (self.num_edge_samples,))
      tgt_neg_eid = torch.randint(0, E, (self.num_edge_samples,))

    query_edge_pairs = torch.stack([
        torch.cat([src_pos_eid, src_neg_eid]),
        torch.cat([tgt_pos_eid, tgt_neg_eid]),
    ], dim=1)

    # Binary target: 1 iff the pair is the ground-truth partnership. Labelling by
    # lookup rather than by construction means spatial negatives that happen to
    # be the true partner are labelled positive instead of contradicting it.
    gt_edge_scores = (
        query_edge_pairs[:, 1] == gt_edge_pairs[query_edge_pairs[:, 0], 1]
    ).float()
    return query_edge_pairs, gt_edge_scores

  def build_face_octbvh(self, face_to_vpos):
    F = face_to_vpos.shape[0]
    vertices = face_to_vpos.reshape(-1, 3)
    triangles = torch.arange(F * 3).view(F, 3)

    octbvh = OctBVH(
        self.depth, self.full_depth, device='cpu', mode=self.bvh_mode,
        bbox_quantize_depth=None, tri_quantize_depth=None,
        bvh_depth=self.bvh_depth)

    idx = octbvh.build_octree(vertices, triangles)
    if self.nempty:
      face_to_node = idx
    else:
      face_to_node = octbvh.nempty_index(self.depth)[idx]
    return octbvh, face_to_node

  def build_vertex_octree(self, face_to_vpos):
    vertices = face_to_vpos.reshape(-1, 3)
    points = Points(vertices)
    octree = Octree(self.depth, self.full_depth)
    vertex_to_node = octree.build_octree(points)
    return octree, vertex_to_node

  def __call__(self, sample, idx):
    output = {}
    mesh = sample['mesh']
    output['mesh'] = mesh

    face_to_vid, face_to_vpos = edge_utils.build_sorted_faces(mesh)
    gt_edge_pairs = edge_utils.build_edge_pairs(face_to_vid)
    face_to_vpos_clean = face_to_vpos.clone()

    if self.noise_std_range is not None:
      low, high = self.noise_std_range
      noise_std = torch.empty(1).uniform_(low, high).item()
    else:
      noise_std = self.noise_std
    if noise_std > 0.0:
      noise = torch.randn_like(face_to_vpos) * noise_std
      face_to_vpos = face_to_vpos + noise
      face_to_vpos = torch.clamp(face_to_vpos, -1.0, 1.0)

    octbvh, face_to_node = self.build_face_octbvh(face_to_vpos)
    octree_vertex, vertex_to_node = self.build_vertex_octree(face_to_vpos)

    output['face_to_vpos'] = face_to_vpos
    output['face_to_vpos_clean'] = face_to_vpos_clean
    output['octbvh'] = octbvh
    output['face_to_node'] = face_to_node
    output['octree_vertex'] = octree_vertex
    output['vertex_to_node'] = vertex_to_node
    output['gt_edge_pairs'] = gt_edge_pairs

    query_edge_pairs, gt_edge_scores = self.build_edge_scores(
        face_to_vpos, gt_edge_pairs, sample['uid'])
    output['query_edge_pairs'] = query_edge_pairs
    output['gt_edge_scores'] = gt_edge_scores

    return output


class ReadFile:

  def __init__(self, flags):
    self.flags = flags
    self.location = flags.location

  def __call__(self, uid):
    output = {}
    output['uid'] = uid
    filename_mesh = self.flags.location % tuple(uid.split('/'))
    mesh = mesh_utils.load_processed_mesh(
        filename_mesh, depth=self.flags.depth, quantize_method="floor",
        mesh_rotation=self.flags.get("mesh_rotation", (0.0, 0.0, 0.0)),
        mesh_normalization=self.flags.mesh_normalization)
    output['mesh'] = mesh
    return output


class CollateBatch(ocnn.dataset.CollateBatch):
  """Collate that merges per-sample OctBVHs and concatenates per-sample tensors.

  ``query_edge_pairs`` / ``gt_edge_pairs`` are per-sample edge indices in
  ``[0, F_i*3)``, so we offset each sample by the running edge count before
  concatenation. ``face_to_node`` indexes into per-sample finest-depth node
  space, so we offset by the running ``nnum[depth]`` (full-space) or
  ``nnum_nempty[depth]`` (nempty-space) count depending on ``nempty``.
  ``vertex_to_node`` always indexes the compact non-empty vertex-octree nodes.
  """

  def __init__(self, merge_points: bool = False, nempty: bool = False):
    super().__init__(merge_points=merge_points)
    self.nempty = nempty

  def __call__(self, batch: list):
    outputs = super().__call__(batch)
    B = len(batch)
    depth = batch[0]['octbvh'].depth

    face_counts = torch.tensor(
        [b['face_to_vpos'].shape[0] for b in batch], dtype=torch.long)
    edge_offsets = cumsum(face_counts * 3, dim=0, exclusive=True)

    if self.nempty:
      node_counts = torch.tensor(
          [b['octbvh'].nnum_nempty[depth] for b in batch], dtype=torch.long)
    else:
      node_counts = torch.tensor(
          [b['octbvh'].nnum[depth] for b in batch], dtype=torch.long)
    node_offsets = cumsum(node_counts, dim=0, exclusive=True)
    vertex_node_counts = torch.tensor(
        [b['octree_vertex'].nnum_nempty[depth] for b in batch], dtype=torch.long)
    vertex_node_offsets = cumsum(vertex_node_counts, dim=0, exclusive=True)

    for key in ['gt_edge_pairs', 'query_edge_pairs']:
      outputs[key] = torch.cat([
          outputs[key][i] + edge_offsets[i] for i in range(B)
      ], dim=0)
    outputs['face_to_node'] = torch.cat([
        outputs['face_to_node'][i] + node_offsets[i] for i in range(B)
    ], dim=0)
    outputs['vertex_to_node'] = torch.cat([
        outputs['vertex_to_node'][i] + vertex_node_offsets[i]
        for i in range(B)
    ], dim=0)
    for key in ['face_to_vpos', 'face_to_vpos_clean', 'gt_edge_scores']:
      outputs[key] = torch.cat(outputs[key], dim=0)

    octbvh = merge_octbvhs(outputs['octbvh'])
    octbvh.construct_all_neigh()
    outputs['octbvh'] = octbvh

    return outputs


class Dataset(thsolver.Dataset):

  def __getitem__(self, idx):
    sample = (self.samples[idx] if self.in_memory else
              self.read_file(self.filenames[idx]))
    output = self.transform(sample, idx)
    output['label'] = self.labels[idx]
    output['filename'] = self.filenames[idx]
    return output


def get_octedge_bvh_dataset(flags):
  transform = TransformShape(flags)
  read_file = ReadFile(flags)
  dataset = Dataset(flags.location, flags.filelist, transform, read_file)
  nempty = flags.get('nempty', False)
  collate_fn = CollateBatch(merge_points=False, nempty=nempty)
  return dataset, collate_fn
