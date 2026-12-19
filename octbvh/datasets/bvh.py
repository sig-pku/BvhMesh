import ocnn
import torch
import thsolver
import trimesh
from ocnn.octree import Points
from ocnn.utils import cumsum
from octbvh.octbvh import OctBVH, merge_octbvhs
from octbvh.utils import mesh_utils, edge_utils, triangle_noise


class TransformShape:

  def __init__(self, flags):
    self.flags = flags
    self.bvh_mode = flags.bvh_mode
    self.bbox_quantize_depth = flags.get('bbox_quantize_depth', None)
    self.tri_quantize_depth = flags.get('tri_quantize_depth', None)
    self.bvh_depth = flags.get('bvh_depth', None)
    self.nempty = flags.get('nempty', False)
    self.compute_edge_pairs = flags.get('compute_edge_pairs', False)
    self.build_surface_octree = flags.get('build_surface_octree', False)
    self.surface_sample_count = flags.get('surface_sample_count', 200000)
    # Default to no jitter so configs predating these keys (every all_configs.yaml
    # written before this feature) still load.
    self.tri_jitter_mode = flags.get('tri_jitter_mode', '')
    self.tri_jitter_alpha_range = flags.get('tri_jitter_alpha_range', (0.0, 0.0))
    self.tri_jitter_beta = flags.get('tri_jitter_beta', 0.0)

  def _build_surface_octbvh(self, mesh: trimesh.Trimesh,
                            face_to_vpos: torch.Tensor):
    surface_points, _ = trimesh.sample.sample_surface(
        mesh, self.surface_sample_count)
    surface_points = torch.from_numpy(surface_points).float()
    tri_centers = face_to_vpos.mean(dim=1).float()
    points = torch.cat([surface_points, tri_centers], dim=0)

    surface_octbvh = OctBVH(
        self.bvh_depth, self.flags.full_depth, device='cpu',
        mode=self.bvh_mode, bvh_depth=self.bvh_depth)
    super(OctBVH, surface_octbvh).build_octree(Points(points))
    return surface_octbvh

  def __call__(self, sample, idx):
    mesh = sample['mesh']
    octbvh = OctBVH(
        self.flags.depth, self.flags.full_depth, device='cpu',
        mode=self.bvh_mode, bbox_quantize_depth=self.bbox_quantize_depth,
        tri_quantize_depth=self.tri_quantize_depth,
        bvh_depth=self.bvh_depth)

    face_to_vid, face_to_vpos = edge_utils.build_sorted_faces(mesh)
    F = face_to_vpos.shape[0]
    vertices = face_to_vpos.reshape(-1, 3)
    faces = torch.arange(F * 3, dtype=torch.long).view(F, 3)
    build_points = None
    if self.tri_jitter_mode:
      build_points = triangle_noise.sample_build_points(
          face_to_vpos, self.tri_jitter_mode, self.tri_jitter_alpha_range,
          self.tri_jitter_beta)
    leaf_idx = octbvh.build_octree(vertices, faces, build_points)

    output = {'octbvh': octbvh}
    if self.build_surface_octree:
      surface_octbvh = self._build_surface_octbvh(mesh, face_to_vpos)
      output['surface_octbvh'] = surface_octbvh

    if self.compute_edge_pairs:
      face_to_node = (leaf_idx if self.nempty
                      else octbvh.nempty_index(self.flags.depth)[leaf_idx])
      output['gt_edge_pairs'] = edge_utils.build_edge_pairs(face_to_vid)
      output['face_to_node'] = face_to_node
    return output


class ReadFile:

  def __init__(self, flags):
    self.flags = flags
    self.location = flags.location

  def __call__(self, uid):
    output = {}
    output['uid'] = uid
    if self.flags.get("load_mesh"):
      filename_mesh = self.flags.location % tuple(uid.split('/'))
      mesh = mesh_utils.load_processed_mesh(
          filename_mesh, depth=self.flags.depth, quantize_method="floor",
          mesh_rotation=self.flags.get("mesh_rotation", (0.0, 0.0, 0.0)),
          mesh_normalization=self.flags.mesh_normalization)
      output['mesh'] = mesh
    return output


class CollateBatch(ocnn.dataset.CollateBatch):

  def __init__(self, merge_points: bool = False, nempty: bool = False):
    super().__init__(merge_points=merge_points)
    self.nempty = nempty

  def __call__(self, batch: list):
    outputs = super().__call__(batch)

    has_edge_pairs = 'gt_edge_pairs' in batch[0]
    if has_edge_pairs:
      depth = batch[0]['octbvh'].depth
      B = len(batch)
      face_counts = torch.tensor(
          [b['face_to_node'].shape[0] for b in batch], dtype=torch.long)
      edge_offsets = cumsum(face_counts * 3, dim=0, exclusive=True)
      if self.nempty:
        node_counts = torch.tensor(
            [b['octbvh'].nnum_nempty[depth] for b in batch], dtype=torch.long)
      else:
        node_counts = torch.tensor(
            [b['octbvh'].nnum[depth] for b in batch], dtype=torch.long)
      node_offsets = cumsum(node_counts, dim=0, exclusive=True)
      outputs['gt_edge_pairs'] = torch.cat([
          outputs['gt_edge_pairs'][i] + edge_offsets[i] for i in range(B)
      ], dim=0)
      outputs['face_to_node'] = torch.cat([
          outputs['face_to_node'][i] + node_offsets[i] for i in range(B)
      ], dim=0)

    for key in batch[0].keys():
      if 'octbvh' in key:
        octbvh = merge_octbvhs(outputs[key])
        octbvh.construct_all_neigh()
        outputs[key] = octbvh

    return outputs


def collate_func(batch):
  output = CollateBatch(merge_points=False)(batch)
  return output


class Dataset(thsolver.Dataset):

  def __getitem__(self, idx):
    sample = (self.samples[idx] if self.in_memory else
              self.read_file(self.filenames[idx]))
    output = self.transform(sample, idx)
    output['label'] = self.labels[idx]
    output['filename'] = self.filenames[idx]
    return output


def get_bvh_dataset(flags):
  # Choose transform based on whether we need sampled octree
  transform = TransformShape(flags)
  read_file = ReadFile(flags)
  dataset = Dataset(flags.location, flags.filelist, transform, read_file)
  nempty = flags.get('nempty', False)
  collate_fn = CollateBatch(merge_points=False, nempty=nempty)
  return dataset, collate_fn
