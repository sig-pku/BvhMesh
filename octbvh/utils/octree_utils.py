import os
import torch
import numpy as np
import trimesh
from ocnn.nn import octree2voxel, octree_pad
from ocnn.octree import Octree
import copy

def voxel2mesh(voxel, threshold=0.4, use_vertex_normal: bool = False):
  verts, faces, vertex_normals = _voxel2mesh(voxel, threshold)
  if use_vertex_normal:
    return trimesh.Trimesh(vertices=verts, faces=faces, vertex_normals=vertex_normals)
  else:
    return trimesh.Trimesh(vertices=verts, faces=faces)


def _voxel2mesh(voxels, threshold=0.5):

  top_verts = [[0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]]
  top_faces = [[0, 1, 3], [1, 2, 3]]
  top_normals = [[0, 0, 1], [0, 0, 1], [0, 0, 1], [0, 0, 1]]

  bottom_verts = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]]
  bottom_faces = [[1, 0, 3], [2, 1, 3]]
  bottom_normals = [[0, 0, -1], [0, 0, -1], [0, 0, -1], [0, 0, -1]]

  left_verts = [[0, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 1]]
  left_faces = [[0, 1, 3], [2, 0, 3]]
  left_normals = [[-1, 0, 0], [-1, 0, 0], [-1, 0, 0], [-1, 0, 0]]

  right_verts = [[1, 0, 0], [1, 0, 1], [1, 1, 0], [1, 1, 1]]
  right_faces = [[1, 0, 3], [0, 2, 3]]
  right_normals = [[1, 0, 0], [1, 0, 0], [1, 0, 0], [1, 0, 0]]

  front_verts = [[0, 1, 0], [1, 1, 0], [0, 1, 1], [1, 1, 1]]
  front_faces = [[1, 0, 3], [0, 2, 3]]
  front_normals = [[0, 1, 0], [0, 1, 0], [0, 1, 0], [0, 1, 0]]

  back_verts = [[0, 0, 0], [1, 0, 0], [0, 0, 1], [1, 0, 1]]
  back_faces = [[0, 1, 3], [2, 0, 3]]
  back_normals = [[0, -1, 0], [0, -1, 0], [0, -1, 0], [0, -1, 0]]

  vert_scale = 1.0
  top_verts = np.array(top_verts) * vert_scale
  top_faces = np.array(top_faces)
  bottom_verts = np.array(bottom_verts) * vert_scale
  bottom_faces = np.array(bottom_faces)
  left_verts = np.array(left_verts) * vert_scale
  left_faces = np.array(left_faces)
  right_verts = np.array(right_verts) * vert_scale
  right_faces = np.array(right_faces)
  front_verts = np.array(front_verts) * vert_scale
  front_faces = np.array(front_faces)
  back_verts = np.array(back_verts) * vert_scale
  back_faces = np.array(back_faces)

  dim = voxels.shape[0]
  new_voxels = np.zeros((dim+2, dim+2, dim+2))
  new_voxels[1:dim+1, 1:dim+1, 1:dim+1] = voxels
  voxels = new_voxels

  scale = 2/dim
  verts = []
  faces = []
  vertex_normals = []
  curr_vert = 0
  a, b, c = np.where(voxels > threshold)

  for i, j, k in zip(a, b, c):
    if voxels[i, j, k+1] < threshold:
      verts.extend(scale * (top_verts + np.array([[i-1, j-1, k-1]])))
      faces.extend(top_faces + curr_vert)
      vertex_normals.extend(top_normals)
      curr_vert += len(top_verts)

    if voxels[i, j, k-1] < threshold:
      verts.extend(
          scale * (bottom_verts + np.array([[i-1, j-1, k-1]])))
      faces.extend(bottom_faces + curr_vert)
      vertex_normals.extend(bottom_normals)
      curr_vert += len(bottom_verts)

    if voxels[i-1, j, k] < threshold:
      verts.extend(scale * (left_verts +
                   np.array([[i-1, j-1, k-1]])))
      faces.extend(left_faces + curr_vert)
      vertex_normals.extend(left_normals)
      curr_vert += len(left_verts)

    if voxels[i+1, j, k] < threshold:
      verts.extend(scale * (right_verts +
                   np.array([[i-1, j-1, k-1]])))
      faces.extend(right_faces + curr_vert)
      vertex_normals.extend(right_normals)
      curr_vert += len(right_verts)

    if voxels[i, j+1, k] < threshold:
      verts.extend(scale * (front_verts +
                   np.array([[i-1, j-1, k-1]])))
      faces.extend(front_faces + curr_vert)
      vertex_normals.extend(front_normals)
      curr_vert += len(front_verts)

    if voxels[i, j-1, k] < threshold:
      verts.extend(scale * (back_verts +
                   np.array([[i-1, j-1, k-1]])))
      faces.extend(back_faces + curr_vert)
      vertex_normals.extend(back_normals)
      curr_vert += len(back_verts)

  return np.array(verts) - 1, np.array(faces), np.array(vertex_normals)


def export_octree(octree, depth, save_dir=None, index=0):
  try:
    os.makedirs(save_dir, exist_ok=True)
  except FileExistsError:
    pass
  batch_id = octree.batch_id(depth=depth, nempty=False)
  data = torch.ones((len(batch_id), 1), device=octree.device)
  data = octree2voxel(data=data, octree=octree, depth=depth, nempty=False)
  data = data.permute(0, 4, 1, 2, 3).contiguous()

  batch_size = octree.batch_size

  for i in range(batch_size):
    voxel = data[i].squeeze().cpu().numpy()
    mesh = voxel2mesh(voxel)
    if isinstance(index, int):
      filename = f'{index + i}.obj'
    elif isinstance(index, list):
      filename = f'{index[i]}.obj'
    os.makedirs(os.path.dirname(os.path.join(save_dir, filename)), exist_ok=True)
    mesh.export(os.path.join(save_dir, filename))

def bin_to_dec(seq: torch.Tensor, step: int = 1):
  weights = 2 ** torch.arange(8 ** (step - 1), device=seq.device)
  seq = (seq * weights.unsqueeze(0)).sum(dim=1)
  return seq


def dec_to_bin(seq: torch.Tensor, step: int = 1):
  weights = 2 ** torch.arange(8 ** (step - 1), device=seq.device)
  seq = seq.unsqueeze(1).repeat(1, 8 ** (step - 1))
  seq = seq & weights.unsqueeze(0)
  seq = (seq > 0).long()
  return seq

def octree2seq(octree: Octree, depth_list: list, convert: bool = True):
  seq = []
  for i in range(len(depth_list) - 1):
    outer_depth = depth_list[i]
    step = depth_list[i + 1] - depth_list[i]
    last_depth = outer_depth + step - 1
    child = (octree.children[last_depth] >= 0).long()
    for inner_depth in range(outer_depth, last_depth)[::-1]:
      child = child.reshape(octree.nnum_nempty[inner_depth], -1)
      child = octree_pad(child, octree, inner_depth)
    if convert and step > 1:
      child = bin_to_dec(child, step)
    seq.append(child)

  return seq

def octree2split(octbvh, depth):
  child_occ = (octbvh.children[depth + 1] >= 0).long()  # [nnum[d+1]]
  split = child_occ.reshape(-1, 8)                      # [nnum_nempty[d], 8]
  return split
  

def split2octree(octbvh, split, depth):
  octbvh.octree_grow(depth + 1)
  labels = split.reshape(-1).to(octbvh.device).long()
  octbvh.octree_split(labels, depth + 1)
  return octbvh


def seq2octree(octree, seq, depth_list, threshold=0.0, convert=True):

  octree_out = copy.deepcopy(octree)
  for i in range(len(depth_list) - 1):
    step = depth_list[i + 1] - depth_list[i]
    label = copy.deepcopy(seq[i])
    if convert and step > 1:
      label = dec_to_bin(label, step)
    label = (label > threshold).long()

    outer_depth = depth_list[i]
    last_depth = outer_depth + step - 1
    for inter_depth in range(outer_depth, last_depth + 1):
      label = label.reshape(octree_out.nnum[inter_depth], -1)
      label_d = label.any(dim=1).long()
      label = label[label_d.bool()]

      if torch.numel(label_d) == 0:
        label_d = torch.zeros((8,), dtype=torch.long, device=octree.device)
      octree_out.octree_split(label_d, depth=inter_depth)
      octree_out.octree_grow(inter_depth + 1)
  return octree_out