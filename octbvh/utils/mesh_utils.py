import trimesh
import numpy as np
import pickle
# import pymeshlab
import torch
import os
import math
from typing import Sequence
from ocnn.octree import shuffled_key, xyz2key, key2xyz
from ocnn.nn import octree2voxel
from tqdm import tqdm
from octbvh.utils.utils import scale_to_unit_cube, scale_to_unit_sphere


def quantize_coords(
    coords,
    depth,
    mode: str = "floor",
    coord_mode: str = "boundary"):
  scale = 2 ** (depth - 1)
  quantized = (coords + 1.0) * scale

  if mode == "floor":
    quantized = torch.floor(quantized)
  elif mode == "ceil":
    quantized = torch.ceil(quantized)
  else:
    raise ValueError(f"Invalid mode: {mode}")

  if coord_mode == "boundary":
    max_value = 1 << depth
  elif coord_mode == "center":
    max_value = (1 << depth) - 1
  else:
    raise ValueError(f"Invalid coord_mode: {coord_mode}")

  quantized = quantized.clamp(min=0, max=max_value)
  return quantized.long()

def dequantize_coords(coords, depth, coord_mode: str = "center"):
  scale = 2 ** (depth - 1)
  if coord_mode == "center":
    coords = coords.float() + 0.5
  elif coord_mode == "boundary":
    coords = coords.float()
  else:
    raise ValueError(f"Invalid dequantize mode: {coord_mode}")
  return coords / scale - 1.0


def rotate_mesh(
    mesh: trimesh.Trimesh,
    mesh_rotation: Sequence[float] = (0.0, 0.0, 0.0)) -> trimesh.Trimesh:
  mesh_rotation = np.asarray(mesh_rotation, dtype=np.float32)
  if np.allclose(mesh_rotation, 0.0):
    return mesh

  transform = trimesh.transformations.euler_matrix(
      *np.deg2rad(mesh_rotation), axes='sxyz')
  mesh.apply_transform(transform)
  return mesh


def load_mesh_dump(filename_mesh: str) -> trimesh.Trimesh:
  with open(filename_mesh, 'rb') as f:
    dump = pickle.load(f)

  start = 0
  vertices = []
  faces = []
  for obj in dump['objects']:
    if obj['vertices'].size == 0 or obj['faces'].size == 0:
      continue
    vertices.append(obj['vertices'])
    faces.append(obj['faces'] + start)
    start += len(obj['vertices'])

  if not vertices:
    raise ValueError(f"Mesh dump has no non-empty objects: {filename_mesh}")

  vertices = np.concatenate(vertices, axis=0)
  faces = np.concatenate(faces, axis=0)
  return trimesh.Trimesh(vertices=vertices, faces=faces, process=False)


def load_processed_mesh(
    filename_mesh: str,
    depth: int,
    quantize_method: str = "floor",
    mesh_rotation: Sequence[float] = (0.0, 0.0, 0.0),
    mesh_normalization: str = "unit_cube",
    return_cleanup_stats: bool = False):
  if filename_mesh.endswith('.pickle'):
    mesh = load_mesh_dump(filename_mesh)
    mesh = rotate_mesh(mesh, mesh_rotation)
  else:
    mesh = trimesh.load(filename_mesh, force='mesh')

  return preprocess_mesh(
      mesh, depth=depth, quantize_method=quantize_method,
      mesh_normalization=mesh_normalization,
      return_cleanup_stats=return_cleanup_stats)


def simplify_mesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    iterations: int = 1,
    grid_resolution: int = 1024,
    collapse_voxel_factor: float = 1.0,
    verbose: bool = False) -> tuple[np.ndarray, np.ndarray]:

  mesh = pymeshlab.Mesh(vertex_matrix=vertices, face_matrix=faces)
  ms = pymeshlab.MeshSet()
  ms.add_mesh(mesh, "mesh")
  n_verts_before = vertices.shape[0]
  n_faces_before = faces.shape[0]

  collapse_threshold = 2.0 / grid_resolution * collapse_voxel_factor

  ms.meshing_merge_close_vertices(
      threshold=pymeshlab.PureValue(collapse_threshold))

  ms.meshing_remove_duplicate_faces()
  ms.meshing_remove_null_faces()

  if iterations > 0:
    ms.meshing_isotropic_explicit_remeshing(
        targetlen=pymeshlab.PureValue(collapse_threshold),
        iterations=int(iterations),
        adaptive=False,
        splitflag=False,
        collapseflag=True,
        swapflag=True,
        smoothflag=False,
        reprojectflag=True,
    )

  ms.meshing_remove_duplicate_faces()
  ms.meshing_remove_null_faces()
  ms.meshing_remove_unreferenced_vertices()

  mesh = ms.current_mesh()
  vertices = np.ascontiguousarray(mesh.vertex_matrix(), dtype=np.float64)
  faces = np.ascontiguousarray(mesh.face_matrix(), dtype=np.int32)

  if verbose:
    removed_faces = n_faces_before - faces.shape[0]
    ratio = removed_faces / max(n_faces_before, 1) * 100.0
    print(f"Simplify summary: {n_faces_before} -> {faces.shape[0]} faces "
          f"({removed_faces} removed, {ratio:.1f}%)")
    print(f"                 {n_verts_before} -> {vertices.shape[0]} vertices")

  return vertices, faces


def preprocess_mesh(
    mesh: trimesh.Trimesh,
    depth: int,
    quantize_method: str = "floor",
    mesh_normalization: str = "unit_cube",
    verbose: bool = False,
    return_cleanup_stats: bool = False):

  if mesh.faces.shape[0] == 0:
    raise ValueError("Mesh has no faces.")
  if quantize_method not in ("none", "floor", "mean"):
    raise ValueError(f"Invalid quantize_method: {quantize_method}")

  if mesh_normalization == "unit_sphere":
    normalized_mesh = scale_to_unit_sphere(mesh)
  elif mesh_normalization == "unit_cube":
    normalized_mesh = scale_to_unit_cube(mesh)
  else:
    raise ValueError(f"Invalid mesh_normalization: {mesh_normalization}")
  # normalized_vertices = np.asarray(normalized_mesh.vertices, dtype=np.float64)
  # normalized_faces = np.asarray(normalized_mesh.faces, dtype=np.int64)

  # simplified_vertices, simplified_faces = simplify_mesh(
  #     normalized_vertices, normalized_faces, iterations=3,
  #     grid_resolution=2**depth, collapse_voxel_factor=0.5,
  #     verbose=verbose)

  # processed_mesh = trimesh.Trimesh(
  #     vertices=simplified_vertices, faces=simplified_faces)

  cleaned_mesh, cleanup_stats = cleanup_mesh(normalized_mesh, return_stats=True)
  if quantize_method == "none":
    processed_mesh = cleaned_mesh
  else:
    processed_mesh = mesh_quantize(
        cleaned_mesh, depth=depth, quantize_method=quantize_method)

  if return_cleanup_stats:
    return processed_mesh, cleanup_stats
  return processed_mesh


def split_triangles_independent(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
  """Split mesh into independent triangles (no shared vertices).

  Each triangle gets its own 3 vertices, creating gaps at edges.
  Similar to octbvh output format.

  Args:
    mesh: Input mesh with shared vertices

  Returns:
    New mesh where each triangle has 3 independent vertices
  """
  # Create new vertices: F*3 vertices total
  # Each face gets 3 independent vertices
  new_vertices = mesh.vertices[mesh.faces].reshape(-1, 3)  # (F*3, 3)
  new_faces = np.arange(len(new_vertices)).reshape(-1, 3)  # (F, 3)

  return trimesh.Trimesh(vertices=new_vertices, faces=new_faces, process=False)


def add_vertex_noise(vertices: np.ndarray, noise_std: float) -> np.ndarray:
  noise = np.random.normal(0, noise_std, vertices.shape).astype(vertices.dtype)
  noisy_vertices = vertices + noise
  noisy_vertices = np.clip(noisy_vertices, -1.0, 1.0)

  return noisy_vertices


def _validate_mesh_arrays(vertices: np.ndarray, faces: np.ndarray, stage: str):
  if vertices.shape[0] == 0:
    raise ValueError(f"Mesh has no vertices before {stage}.")
  if faces.shape[0] == 0:
    raise ValueError(f"Mesh has no faces before {stage}.")
  if faces.min() < 0 or faces.max() >= vertices.shape[0]:
    raise ValueError(f"Mesh faces contain invalid vertex indices before {stage}.")
  if not np.isfinite(vertices).all():
    raise ValueError(f"Mesh vertices contain non-finite values before {stage}.")


def cleanup_mesh(
    mesh: trimesh.Trimesh,
    digits_vertex: int = 5,
    return_stats: bool = False):
  vertices = np.asarray(mesh.vertices)
  faces = np.asarray(mesh.faces)
  _validate_mesh_arrays(vertices, faces, "cleanup")

  cleaned_mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
  cleaned_mesh.merge_vertices(digits_vertex=digits_vertex)
  if cleaned_mesh.vertices.shape[0] == 0:
    raise ValueError("Mesh has no vertices after cleanup.")
  nondegenerate = cleaned_mesh.nondegenerate_faces()
  degenerate_face_count = int(cleaned_mesh.faces.shape[0] - nondegenerate.sum())
  cleaned_mesh.update_faces(nondegenerate)
  unique_faces = cleaned_mesh.unique_faces()
  duplicate_face_count = int(cleaned_mesh.faces.shape[0] - unique_faces.sum())
  cleaned_mesh.update_faces(unique_faces)
  cleaned_mesh.remove_unreferenced_vertices()
  if cleaned_mesh.faces.shape[0] == 0:
    raise ValueError("Mesh has no faces after cleanup.")
  if return_stats:
    return cleaned_mesh, {
        "raw_face_count": int(faces.shape[0]),
        "degenerate_face_count": degenerate_face_count,
        "duplicate_face_count": duplicate_face_count,
        "cleaned_face_count": int(cleaned_mesh.faces.shape[0]),
    }
  return cleaned_mesh


def mesh_quantize(mesh, depth, quantize_method="mean"):
  vertices_ = np.asarray(mesh.vertices)
  faces_ = np.asarray(mesh.faces)
  _validate_mesh_arrays(vertices_, faces_, "quantization")

  assert (vertices_ <= 1.05).all() and (vertices_ >= -1.05).all()
  vertices_tensor = torch.from_numpy(vertices_).float()
  scale = 2 ** (depth - 1)

  if quantize_method == "mean":
    vertices_tensor = (vertices_tensor + 1.0) * scale
    key = xyz2key(vertices_tensor[:, 0], vertices_tensor[:, 1],
      vertices_tensor[:, 2], None, depth=depth)
    node_key, idx, counts = torch.unique(
        key, sorted=True, return_inverse=True, return_counts=True)
    vertices_mean = torch.zeros(len(node_key), 3, dtype=torch.float32)
    vertices_mean.scatter_reduce_(0, idx.unsqueeze(-1).expand(-1, 3),
        vertices_tensor, reduce='mean', include_self=False)
    vertices_ = vertices_mean[idx].cpu().numpy()

  elif quantize_method == "floor":
    vertices_ = quantize_coords(vertices_tensor, depth, mode="floor").cpu().numpy()

  cur_mesh = cleanup_mesh(
      trimesh.Trimesh(vertices=vertices_, faces=faces_, process=False))
  cur_mesh.vertices = cur_mesh.vertices / scale - 1.0

  return cur_mesh
