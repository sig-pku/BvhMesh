import argparse
import hashlib
import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import trimesh
from tqdm import tqdm


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(description='Sample Hunyuan3D-Omni point clouds from mesh dumps.')
  parser.add_argument('--root', type=Path, required=True, help='Dataset root containing metadata.csv.')
  parser.add_argument('--mesh_dump_root', type=Path, default=None, help='Root containing mesh_dumps/.')
  parser.add_argument('--point_cloud_root', type=Path, default=None, help='Root used to save point_clouds/.')
  parser.add_argument('--point_cloud_name', type=str, default=None, help='Output point-cloud variant name.')
  parser.add_argument('--num_points', type=int, default=40960)
  parser.add_argument('--normal_mode', type=str, default='flat', choices=['flat', 'smooth'],
                      help='flat leaks the tessellation through per-face normals; smooth does not.')
  parser.add_argument('--seed', type=int, default=0)
  parser.add_argument('--instances', type=str, default=None, help='UID file or comma-separated UIDs.')
  parser.add_argument('--rank', type=int, default=0)
  parser.add_argument('--world_size', type=int, default=1)
  parser.add_argument('--max_workers', type=int, default=16)
  return parser.parse_args()


def load_instances(value: str) -> set[str]:
  path = Path(value)
  entries = path.read_text().splitlines() if path.exists() else value.split(',')
  return {entry.strip().split('/')[-1] for entry in entries if entry.strip()}


def load_mesh(path: Path) -> trimesh.Trimesh:
  with path.open('rb') as f:
    dump = pickle.load(f)

  vertices = []
  faces = []
  vertex_offset = 0
  for obj in dump['objects']:
    obj_vertices = np.asarray(obj['vertices'], dtype=np.float32)
    obj_faces = np.asarray(obj['faces'], dtype=np.int64)
    if obj_vertices.size == 0 or obj_faces.size == 0:
      continue
    vertices.append(obj_vertices)
    faces.append(obj_faces + vertex_offset)
    vertex_offset += len(obj_vertices)

  if not vertices:
    raise ValueError(f'No valid mesh objects found in {path}')

  mesh = trimesh.Trimesh(
    vertices=np.concatenate(vertices, axis=0),
    faces=np.concatenate(faces, axis=0),
    process=False,
  )
  extent = float(mesh.extents.max())
  if extent <= 0:
    raise ValueError(f'Mesh has zero extent: {path}')
  mesh.vertices = (mesh.vertices - mesh.bounds.mean(axis=0)) * (1.96 / extent)
  return mesh


def instance_seed(seed: int, uid: str) -> int:
  digest = hashlib.sha256(f'{seed}:{uid}'.encode('utf-8')).digest()
  return int.from_bytes(digest[:8], byteorder='little', signed=False)


def sample_normals(mesh: trimesh.Trimesh, points: np.ndarray, face_indices: np.ndarray,
                   normal_mode: str) -> np.ndarray:
  """Per-sample normals.

  ``flat`` stores the source triangle's own normal, which makes every sample drawn
  from one triangle carry a bit-identical vector. That turns the point cloud into a
  near-direct readout of the face list (measured: a ridge fit on point-cloud-only
  features recovers log2(face count) with held-out R^2 = 0.845), so a face-count
  condition trained alongside it is redundant and never learns. ``smooth`` interpolates
  the vertex normals over the triangle instead, which drops that to R^2 = 0.09.

  Vertices are welded first. ``load_mesh`` builds the mesh with ``process=False``, so
  assets exported with split vertices keep them, and there a vertex belongs to exactly
  one face -- making ``vertex_normals`` equal to that face's normal and the
  interpolation a no-op. Measured before welding: 8% of ObjaverseXL_sketchfab assets
  were left completely unsmoothed (p90 of unchanged normals 0.96), and its meshes carry
  46% duplicate vertices. Welding takes that to 0%.
  """
  if normal_mode == 'flat':
    return np.asarray(mesh.face_normals[face_indices], dtype=np.float32)

  # merge_vertices only reindexes faces, it does not reorder or drop them, so the
  # face_indices from sampling stay valid and the surface itself is unchanged.
  welded = mesh.copy()
  welded.merge_vertices()
  if len(welded.faces) != len(mesh.faces):
    raise ValueError(f'merge_vertices changed the face count: {len(mesh.faces)} -> {len(welded.faces)}')

  triangles = welded.triangles[face_indices]
  barycentric = trimesh.triangles.points_to_barycentric(triangles, points)
  vertex_normals = np.asarray(welded.vertex_normals)[welded.faces[face_indices]]
  normals = (vertex_normals * barycentric[:, :, None]).sum(axis=1)
  # Vertex normals cancel out on degenerate/inconsistent geometry; keep the face
  # normal there rather than emitting a zero vector.
  lengths = np.linalg.norm(normals, axis=1, keepdims=True)
  face_normals = np.asarray(mesh.face_normals[face_indices], dtype=np.float32)
  return np.where(lengths > 1e-8, normals, face_normals).astype(np.float32)


def sample_instance(task: tuple[str, Path, Path, int, int, str]) -> dict:
  uid, mesh_path, output_path, num_points, seed, normal_mode = task
  if output_path.exists():
    return {
      'sha256': uid,
      'point_cloud_sampled': True,
      'point_cloud_points': num_points,
    }

  mesh = load_mesh(mesh_path)
  points, face_indices = trimesh.sample.sample_surface(
    mesh,
    num_points,
    seed=np.random.default_rng(instance_seed(seed, uid)),
  )
  normals = sample_normals(mesh, points, face_indices, normal_mode)
  normal_lengths = np.linalg.norm(normals, axis=1, keepdims=True)
  if np.any(normal_lengths <= 0) or not np.isfinite(points).all() or not np.isfinite(normals).all():
    raise ValueError(f'Invalid sampled point cloud: {mesh_path}')
  normals = normals / normal_lengths
  if np.abs(points).max() > 0.9801:
    raise ValueError(f'Sampled points out of range: {mesh_path}')

  np.savez_compressed(
    output_path,
    points=points.astype(np.float16),
    normals=normals.astype(np.float16),
  )
  return {
    'sha256': uid,
    'point_cloud_sampled': True,
    'point_cloud_points': num_points,
  }


def main() -> None:
  args = parse_args()
  if args.num_points <= 0:
    raise ValueError('--num_points must be positive')
  if args.world_size <= 0 or not 0 <= args.rank < args.world_size:
    raise ValueError('--rank must satisfy 0 <= rank < world_size')
  if args.max_workers <= 0:
    raise ValueError('--max_workers must be positive')

  mesh_dump_root = args.mesh_dump_root or args.root
  point_cloud_root = args.point_cloud_root or args.root
  point_cloud_name = args.point_cloud_name or f'hunyuan3d_omni_{args.num_points}'
  mesh_dump_dir = mesh_dump_root / 'mesh_dumps'
  output_dir = point_cloud_root / 'point_clouds' / point_cloud_name
  records_dir = output_dir / 'new_records'
  output_dir.mkdir(parents=True, exist_ok=True)
  records_dir.mkdir(parents=True, exist_ok=True)

  metadata_path = args.root / 'metadata.csv'
  if not metadata_path.exists():
    raise FileNotFoundError(f'metadata.csv not found: {metadata_path}')
  metadata = pd.read_csv(metadata_path).set_index('sha256')
  mesh_metadata_path = mesh_dump_dir / 'metadata.csv'
  if mesh_metadata_path.exists():
    metadata = metadata.combine_first(pd.read_csv(mesh_metadata_path).set_index('sha256'))
  if 'mesh_dumped' in metadata.columns:
    metadata = metadata[metadata['mesh_dumped'].fillna(False).astype(bool)]
  if args.instances is not None:
    metadata = metadata[metadata.index.isin(load_instances(args.instances))]

  uids = metadata.index.astype(str).tolist()
  start = len(uids) * args.rank // args.world_size
  end = len(uids) * (args.rank + 1) // args.world_size
  uids = uids[start:end]
  tasks = [
    (
      uid,
      mesh_dump_dir / f'{uid}.pickle',
      output_dir / f'{uid}.npz',
      args.num_points,
      args.seed,
      args.normal_mode,
    )
    for uid in uids
  ]

  with ProcessPoolExecutor(max_workers=args.max_workers) as executor:
    records = list(tqdm(
      executor.map(sample_instance, tasks),
      total=len(tasks),
      desc='Sampling point clouds',
    ))

  columns = ['sha256', 'point_cloud_sampled', 'point_cloud_points']
  pd.DataFrame.from_records(records, columns=columns).to_csv(
    records_dir / f'part_{args.rank}.csv',
    index=False,
  )


if __name__ == '__main__':
  main()
