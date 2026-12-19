import ocnn
import torch
import trimesh
import thsolver
from ocnn.octree import Octree, Points
from octbvh.utils import mesh_utils, edge_utils


class TransformShape:

  def __init__(self, flags):
    self.flags = flags
    self.depth = flags.depth
    self.full_depth = flags.full_depth
    self.num_edge_samples = flags.get('num_edge_samples', 100000)
    self.noise_std = flags.get('noise_std', 0.0)
    self.negative_mode = flags.get('negative_mode', 'random')
    self.negative_size = flags.get('negative_size', 20)

  def build_vertex_octree(self, mesh):
    """Build Octree from unique vertex positions + normals."""
    vertices = torch.from_numpy(mesh.vertices).float()
    normals = torch.from_numpy(mesh.vertex_normals.copy()).float()
    points = Points(vertices, normals)
    octree = Octree(self.depth, self.full_depth)
    octree.build_octree(points)
    return octree

  def build_edge_scores(self, face_to_vpos, gt_edge_pairs):
    """Sample query edge pairs with balanced positive/negative labels."""
    E = face_to_vpos.shape[0] * 3

    src_pos_eid = torch.randint(0, E, (self.num_edge_samples,))
    tgt_pos_eid = gt_edge_pairs[src_pos_eid, 1]

    if self.negative_mode in ('window', 'knn'):
      cand_pairs = edge_utils.get_query_edge_pairs(
          face_to_vpos, mode=self.negative_mode,
          matching_size=self.negative_size)
      if cand_pairs.shape[0] > 0:
        neg_idx = torch.randint(
            0, cand_pairs.shape[0], (self.num_edge_samples,))
        src_neg_eid = cand_pairs[neg_idx, 0]
        tgt_neg_eid = cand_pairs[neg_idx, 1]
      else:
        src_neg_eid = torch.randint(0, E, (self.num_edge_samples,))
        tgt_neg_eid = torch.randint(0, E, (self.num_edge_samples,))
    else:
      src_neg_eid = torch.randint(0, E, (self.num_edge_samples,))
      tgt_neg_eid = torch.randint(0, E, (self.num_edge_samples,))

    query_edge_pairs = torch.stack([
        torch.cat([src_pos_eid, src_neg_eid]),
        torch.cat([tgt_pos_eid, tgt_neg_eid]),
    ], dim=1)  # (N, 2)

    gt_edge_scores = (
        query_edge_pairs[:, 1] == gt_edge_pairs[query_edge_pairs[:, 0], 1]
    ).float()
    return query_edge_pairs, gt_edge_scores

  def __call__(self, sample, idx):
    output = {}
    mesh = sample['mesh']
    output['mesh'] = mesh

    # Quantize mesh first
    mesh = mesh_utils.mesh_quantize(mesh, self.depth)

    # Extract GT data from original mesh
    face_to_vid, face_to_vpos = edge_utils.build_sorted_faces(mesh)
    gt_edge_pairs = edge_utils.build_edge_pairs(face_to_vid)

    # Apply noise augmentation if enabled
    if self.noise_std > 0.0:
      # 1. Directly add noise to face_to_vpos
      noise = torch.randn_like(face_to_vpos) * self.noise_std
      face_to_vpos = face_to_vpos + noise
      face_to_vpos = torch.clamp(face_to_vpos, -1.0, 1.0)

      # 2. Treat noisy face_to_vpos as independent vertices
      # face_to_vpos: (F, 3, 3) -> vertices: (F*3, 3)
      vertices = face_to_vpos.reshape(-1, 3)

      # 3. Compute face normals from noisy face_to_vpos
      # Face normal = (v1-v0) × (v2-v0)
      v0 = face_to_vpos[:, 0]  # (F, 3)
      v1 = face_to_vpos[:, 1]  # (F, 3)
      v2 = face_to_vpos[:, 2]  # (F, 3)
      face_normals = torch.cross(v1 - v0, v2 - v0, dim=-1)  # (F, 3)
      face_normals = torch.nn.functional.normalize(face_normals, dim=-1)

      # 4. Each vertex uses its face's normal
      # Replicate face normals 3 times for the 3 vertices of each face
      normals = face_normals.repeat_interleave(3, dim=0)  # (F*3, 3)

      # 5. Build vertex octree
      points = Points(vertices, normals)
      octree_vertex = Octree(self.depth, self.full_depth)
      octree_vertex.build_octree(points)
    else:
      # Use original mesh data
      octree_vertex = self.build_vertex_octree(mesh)

    output['face_to_vpos'] = face_to_vpos  # (F, 3, 3)
    output['octree_vertex'] = octree_vertex
    output['gt_edge_pairs'] = gt_edge_pairs

    # Sample query pairs
    query_edge_pairs, gt_edge_scores = self.build_edge_scores(
        face_to_vpos, gt_edge_pairs)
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


def collate_func(batch):
  output = ocnn.dataset.CollateBatch(merge_points=False)(batch)
  for key in ['face_to_vpos', 'query_edge_pairs',
              'gt_edge_pairs', 'gt_edge_scores']:
    if key in output and isinstance(output[key], list):
      output[key] = torch.cat(output[key], dim=0)
  return output


class Dataset(thsolver.Dataset):

  def __getitem__(self, idx):
    sample = (self.samples[idx] if self.in_memory else
              self.read_file(self.filenames[idx]))
    output = self.transform(sample, idx)
    output['label'] = self.labels[idx]
    output['filename'] = self.filenames[idx]
    return output


def get_octedge_dataset(flags):
  transform = TransformShape(flags)
  read_file = ReadFile(flags)
  dataset = Dataset(flags.location, flags.filelist, transform, read_file)
  return dataset, collate_func
