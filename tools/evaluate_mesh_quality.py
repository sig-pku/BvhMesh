"""Evaluate topology and surface quality for LATO and MeshFlow reconstructions.

The default paths compare both reconstruction directories against the matching
input meshes saved by the MeshFlow VAE inference script. Example:

  python tools/evaluate_mesh_quality.py --num-workers 8 --num-samples 10000

Run this command from the BVHMesh repository root with the ``octreemesh``
environment. Results include one per-mesh CSV per method, a JSON report, and a
long-form summary CSV. Exact self-intersection checks are skipped for very large
meshes by default; pass ``--self-intersection-max-faces 0`` to force exact checks
for every mesh.

Scope: this script reports topology, face counts, and surface precision/recall.
Chamfer, Hausdorff, and normal consistency are produced only by
``tools/compute_mesh_chamfer.py`` so that a single distance protocol backs every
reported number.
"""

import argparse
from collections import Counter
import csv
from dataclasses import dataclass
import json
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree
from tqdm import tqdm
import trimesh


MESH_EXTENSIONS = {'.obj', '.ply', '.stl', '.off', '.glb', '.gltf'}


@dataclass(frozen=True)
class MethodSpec:
  name: str
  pred_dir: Path
  stem_suffix: str
  pred_glob: str
  uid_source: str
  rotation: tuple[float, float, float]


@dataclass(frozen=True)
class EvalConfig:
  num_samples: int
  thresholds: tuple[float, ...]
  normalization: str
  degenerate_area_epsilon: float
  sliver_threshold: float
  compute_self_intersection: bool
  self_intersection_max_faces: int | None
  seed: int


@dataclass(frozen=True)
class EvalTask:
  method: str
  uid: str
  pred_path: Path
  gt_path: Path | None
  rotation: tuple[float, float, float]
  config: EvalConfig


class UnionFind:
  def __init__(self, size: int):
    self.parent = np.arange(size, dtype=np.int64)

  def find(self, item: int) -> int:
    root = item
    while self.parent[root] != root:
      root = int(self.parent[root])
    while self.parent[item] != root:
      next_item = int(self.parent[item])
      self.parent[item] = root
      item = next_item
    return root

  def union(self, first: int, second: int) -> None:
    first_root = self.find(first)
    second_root = self.find(second)
    if first_root != second_root:
      self.parent[second_root] = first_root


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(
      description='Evaluate topology defects, self-intersections, face counts, and '
                  'GT surface precision/recall.')

  parser.add_argument(
      '--lato-dir', type=Path, default=Path('LATO/outputs/toys4k_lato_512'))
  parser.add_argument(
      '--lato2-dir', type=Path, default=Path('LATO.2/outputs/e2e_run/toys4k'))
  parser.add_argument(
      '--meshflow-dir', type=Path,
      default=Path('meshflow/outputs/meshflow_vae/toys4k_filelist/vae_recon'))
  parser.add_argument(
      '--octreemesh-dir', type=Path,
      default=Path('OctreeMesh/logs/vae_trellis/0703_channel32_continue_cube/results/bvh_stitched'))
  parser.add_argument(
      '--octreemesh-glob', default='Toys4k/*/9_stitched.obj',
      help='Glob under --octreemesh-dir. UID is read from the parent directory by default.')
  parser.add_argument(
      '--gt-dir', type=Path,
      default=Path('meshflow/outputs/meshflow_vae/toys4k_filelist/inputs_meshes'))
  parser.add_argument(
      '--methods', nargs='+', default=('lato', 'meshflow'),
      help='Methods to evaluate. Built-ins: lato, lato2, meshflow, octreemesh.')
  parser.add_argument(
      '--output-dir', type=Path,
      default=Path('OctreeMesh/outputs/lato_meshflow_quality'))
  parser.add_argument('--num-samples', type=int, default=10000)
  parser.add_argument(
      '--thresholds', type=float, nargs='+', default=(0.001, 0.005, 0.01),
      help='Surface precision/recall thresholds as absolute distances in the '
           'normalized frame, matching the scale used by compute_mesh_chamfer.py.')
  parser.add_argument(
      '--normalization', choices=('unit_sphere', 'none'), default='unit_sphere',
      help='Normalize GT and prediction independently before surface comparison.')
  parser.add_argument(
      '--degenerate-area-epsilon', type=float, default=1.0e-12,
      help='A face is degenerate when area <= epsilon * bbox_diagonal^2.')
  parser.add_argument('--sliver-threshold', type=float, default=0.1)
  parser.add_argument(
      '--uid-list', type=Path, default=None,
      help='Restrict evaluation to these UIDs (filelist tokens such as Toys4k/<uid> '
           'are accepted). Reports per-method coverage against this list.')
  parser.add_argument(
      '--require-all-methods', action='store_true',
      help='Further restrict evaluation to UIDs every requested method produced, so '
           'quality metrics are compared on identical meshes.')
  parser.add_argument('--num-workers', type=int, default=1)
  parser.add_argument('--seed', type=int, default=0)
  parser.add_argument('--limit', type=int, default=None)
  parser.add_argument(
      '--skip-self-intersection', action='store_true',
      help='Skip Open3D triangle-triangle self-intersection checks.')
  parser.add_argument(
      '--self-intersection-max-faces', type=int, default=100000,
      help='Skip exact self-intersection checks above this face count. Use 0 for no limit.')
  parser.add_argument('--lato-rotation', type=float, nargs=3, default=(0.0, 0.0, 0.0))
  parser.add_argument('--lato2-rotation', type=float, nargs=3, default=(0.0, 0.0, 0.0))
  parser.add_argument('--meshflow-rotation', type=float, nargs=3, default=(0.0, 0.0, 0.0))
  parser.add_argument('--octreemesh-rotation', type=float, nargs=3, default=(0.0, 0.0, 0.0))
  args = parser.parse_args()
  if args.num_samples <= 0:
    parser.error('--num-samples must be positive')
  if args.num_workers <= 0:
    parser.error('--num-workers must be positive')
  if any(threshold <= 0 for threshold in args.thresholds):
    parser.error('--thresholds must be positive')
  if args.self_intersection_max_faces < 0:
    parser.error('--self-intersection-max-faces must be non-negative')
  return args


def load_mesh(path: Path) -> trimesh.Trimesh:
  mesh = trimesh.load(path, force='mesh', process=False)
  if not isinstance(mesh, trimesh.Trimesh):
    raise TypeError(f'Unsupported geometry in {path}: {type(mesh)}')
  if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
    raise ValueError(f'Mesh has no vertices or faces: {path}')
  return mesh


def rotate_mesh(mesh: trimesh.Trimesh, rotation: tuple[float, float, float]) -> trimesh.Trimesh:
  if np.allclose(rotation, 0.0):
    return mesh
  transform = trimesh.transformations.euler_matrix(
      *np.deg2rad(np.asarray(rotation)), axes='sxyz')
  rotated = mesh.copy()
  rotated.apply_transform(transform)
  return rotated


def normalize_mesh(mesh: trimesh.Trimesh, normalization: str) -> trimesh.Trimesh:
  if normalization == 'none':
    return mesh
  vertices = np.asarray(mesh.vertices, dtype=np.float64)
  center = (vertices.min(axis=0) + vertices.max(axis=0)) * 0.5
  centered = vertices - center
  radius = np.linalg.norm(centered, axis=1).max()
  if radius <= 0:
    raise ValueError('Cannot normalize a zero-radius mesh.')
  return trimesh.Trimesh(
      vertices=centered / radius,
      faces=np.asarray(mesh.faces, dtype=np.int64),
      process=False)


def mesh_edges(faces: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
  directed = faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
  sorted_edges = np.sort(directed, axis=1)
  unique_edges, inverse, counts = np.unique(
      sorted_edges, axis=0, return_inverse=True, return_counts=True)
  return directed, unique_edges, inverse, counts


def boundary_components(
    boundary_edges: np.ndarray,
    boundary_lengths: np.ndarray,
    bbox_diagonal: float,
) -> dict[str, float | int]:
  if len(boundary_edges) == 0:
    return {
        'boundary_component_count': 0,
        'boundary_loop_count': 0,
        'boundary_chain_count': 0,
        'boundary_branched_component_count': 0,
        'boundary_loop_edge_count': 0,
        'boundary_chain_edge_count': 0,
        'boundary_branched_edge_count': 0,
        'max_boundary_component_length_over_bbox': 0.0,
    }

  boundary_vertices = np.unique(boundary_edges)
  compact = {int(vertex): i for i, vertex in enumerate(boundary_vertices)}
  union_find = UnionFind(len(boundary_vertices))
  degree = Counter()
  for first, second in boundary_edges:
    first = int(first)
    second = int(second)
    union_find.union(compact[first], compact[second])
    degree[first] += 1
    degree[second] += 1

  component_vertices: dict[int, list[int]] = {}
  component_lengths: dict[int, float] = {}
  for vertex in boundary_vertices:
    root = union_find.find(compact[int(vertex)])
    component_vertices.setdefault(root, []).append(int(vertex))
  for edge, length in zip(boundary_edges, boundary_lengths):
    root = union_find.find(compact[int(edge[0])])
    component_lengths[root] = component_lengths.get(root, 0.0) + float(length)

  loops = 0
  chains = 0
  branched = 0
  loop_edges = 0
  chain_edges = 0
  branched_edges = 0
  for vertices in component_vertices.values():
    degrees = np.asarray([degree[vertex] for vertex in vertices])
    edge_count = int(degrees.sum() // 2)
    if np.all(degrees == 2):
      loops += 1
      loop_edges += edge_count
    elif np.count_nonzero(degrees == 1) == 2 and np.all((degrees == 1) | (degrees == 2)):
      chains += 1
      chain_edges += edge_count
    else:
      branched += 1
      branched_edges += edge_count

  return {
      'boundary_component_count': len(component_vertices),
      'boundary_loop_count': loops,
      'boundary_chain_count': chains,
      'boundary_branched_component_count': branched,
      'boundary_loop_edge_count': loop_edges,
      'boundary_chain_edge_count': chain_edges,
      'boundary_branched_edge_count': branched_edges,
      'max_boundary_component_length_over_bbox': max(component_lengths.values()) / bbox_diagonal,
  }


def count_nonmanifold_vertices(faces: np.ndarray, num_vertices: int) -> int:
  vertex_links: list[list[tuple[int, int]]] = [[] for _ in range(num_vertices)]
  forced_nonmanifold = np.zeros(num_vertices, dtype=bool)
  for face in faces:
    first, second, third = (int(value) for value in face)
    if len({first, second, third}) < 3:
      forced_nonmanifold[face] = True
      continue
    vertex_links[first].append((second, third))
    vertex_links[second].append((third, first))
    vertex_links[third].append((first, second))

  nonmanifold = int(forced_nonmanifold.sum())
  for vertex, link_edges in enumerate(vertex_links):
    if forced_nonmanifold[vertex] or not link_edges:
      continue
    degree = Counter()
    adjacency: dict[int, set[int]] = {}
    for first, second in link_edges:
      degree[first] += 1
      degree[second] += 1
      adjacency.setdefault(first, set()).add(second)
      adjacency.setdefault(second, set()).add(first)

    start = next(iter(adjacency))
    stack = [start]
    visited = {start}
    while stack:
      for neighbor in adjacency[stack.pop()]:
        if neighbor not in visited:
          visited.add(neighbor)
          stack.append(neighbor)

    degrees = np.asarray(list(degree.values()))
    connected = len(visited) == len(adjacency)
    interior_fan = np.all(degrees == 2)
    boundary_fan = np.count_nonzero(degrees == 1) == 2 and np.all(
        (degrees == 1) | (degrees == 2))
    if not connected or not (interior_fan or boundary_fan):
      nonmanifold += 1
  return nonmanifold


def face_components(
    faces: np.ndarray,
    inverse_edges: np.ndarray,
    face_areas: np.ndarray,
) -> tuple[int, float, float]:
  num_faces = len(faces)
  union_find = UnionFind(num_faces)
  occurrence_faces = np.repeat(np.arange(num_faces, dtype=np.int64), 3)
  order = np.argsort(inverse_edges, kind='stable')
  sorted_inverse = inverse_edges[order]
  starts = np.r_[0, np.flatnonzero(sorted_inverse[1:] != sorted_inverse[:-1]) + 1]
  ends = np.r_[starts[1:], len(order)]
  for start, end in zip(starts, ends):
    incident = occurrence_faces[order[start:end]]
    for face in incident[1:]:
      union_find.union(int(incident[0]), int(face))

  roots = np.asarray([union_find.find(face) for face in range(num_faces)])
  _, component_inverse = np.unique(roots, return_inverse=True)
  face_counts = np.bincount(component_inverse)
  area_sums = np.bincount(component_inverse, weights=face_areas)
  total_area = face_areas.sum()
  largest_area_ratio = float(area_sums.max() / total_area) if total_area > 0 else 0.0
  return len(face_counts), float(face_counts.max() / num_faces), largest_area_ratio


def inconsistent_winding_edges(directed: np.ndarray, inverse: np.ndarray, counts: np.ndarray) -> int:
  manifold_edge_ids = np.flatnonzero(counts == 2)
  if len(manifold_edge_ids) == 0:
    return 0
  order = np.argsort(inverse, kind='stable')
  sorted_inverse = inverse[order]
  starts = np.r_[0, np.flatnonzero(sorted_inverse[1:] != sorted_inverse[:-1]) + 1]
  inconsistent = 0
  for edge_id in manifold_edge_ids:
    start = starts[edge_id]
    occurrences = directed[order[start:start + 2]]
    if np.array_equal(occurrences[0], occurrences[1]):
      inconsistent += 1
  return inconsistent


def topology_metrics(mesh: trimesh.Trimesh, config: EvalConfig) -> dict[str, float | int | bool]:
  vertices = np.asarray(mesh.vertices, dtype=np.float64)
  faces = np.asarray(mesh.faces, dtype=np.int64)
  directed, unique_edges, inverse, edge_face_counts = mesh_edges(faces)

  bounds = np.stack([vertices.min(axis=0), vertices.max(axis=0)])
  bbox_diagonal = float(np.linalg.norm(bounds[1] - bounds[0]))
  if bbox_diagonal <= 0:
    raise ValueError('Mesh bounding-box diagonal must be positive.')

  edge_lengths = np.linalg.norm(
      vertices[unique_edges[:, 0]] - vertices[unique_edges[:, 1]], axis=1)
  boundary_mask = edge_face_counts == 1
  nonmanifold_edge_mask = edge_face_counts > 2
  boundary_edges = unique_edges[boundary_mask]
  boundary_lengths = edge_lengths[boundary_mask]

  triangles = vertices[faces]
  crosses = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
  face_areas = np.linalg.norm(crosses, axis=1) * 0.5
  degenerate = face_areas <= config.degenerate_area_epsilon * bbox_diagonal ** 2

  squared_lengths = np.sum(
      (triangles[:, [1, 2, 0]] - triangles[:, [0, 1, 2]]) ** 2, axis=2)
  quality = 4.0 * np.sqrt(3.0) * face_areas / np.maximum(
      squared_lengths.sum(axis=1), np.finfo(np.float64).tiny)

  canonical_faces = np.sort(faces, axis=1)
  unique_face_count = len(np.unique(canonical_faces, axis=0))
  used_vertices = np.unique(faces)
  nonmanifold_vertices = count_nonmanifold_vertices(faces, len(vertices))
  component_count, largest_component_face_ratio, largest_component_area_ratio = face_components(
      faces, inverse, face_areas)
  winding_errors = inconsistent_winding_edges(directed, inverse, edge_face_counts)

  metrics: dict[str, float | int | bool] = {
      'num_vertices': len(vertices),
      'num_faces': len(faces),
      'num_edges': len(unique_edges),
      'unused_vertex_count': len(vertices) - len(used_vertices),
      'unused_vertex_ratio': (len(vertices) - len(used_vertices)) / len(vertices),
      'watertight': bool(mesh.is_watertight),
      'boundary_edge_count': int(boundary_mask.sum()),
      'boundary_edge_ratio': float(boundary_mask.mean()),
      'boundary_length': float(boundary_lengths.sum()),
      'boundary_length_over_bbox': float(boundary_lengths.sum() / bbox_diagonal),
      'nonmanifold_edge_count': int(nonmanifold_edge_mask.sum()),
      'nonmanifold_edge_ratio': float(nonmanifold_edge_mask.mean()),
      'nonmanifold_vertex_count': nonmanifold_vertices,
      'nonmanifold_vertex_ratio': nonmanifold_vertices / len(vertices),
      'inconsistent_winding_edge_count': winding_errors,
      'inconsistent_winding_edge_ratio': winding_errors / len(unique_edges),
      'connected_component_count': component_count,
      'largest_component_face_ratio': largest_component_face_ratio,
      'largest_component_area_ratio': largest_component_area_ratio,
      'duplicate_face_count': len(faces) - unique_face_count,
      'duplicate_face_ratio': (len(faces) - unique_face_count) / len(faces),
      'degenerate_face_count': int(degenerate.sum()),
      'degenerate_face_ratio': float(degenerate.mean()),
      'triangle_quality_mean': float(quality.mean()),
      'triangle_quality_median': float(np.median(quality)),
      'triangle_quality_p05': float(np.quantile(quality, 0.05)),
      'sliver_face_count': int((quality < config.sliver_threshold).sum()),
      'sliver_face_ratio': float((quality < config.sliver_threshold).mean()),
  }
  # Per-mesh pass/fail on the defects that are unrecoverable downstream: a mesh
  # with any of them breaks UV unwrapping / subdivision / rigging, so the mean of
  # this flag is the fraction of outputs an artist could actually use. Reported
  # alongside the ratios because a 3% defect ratio spread over every mesh is a
  # very different outcome from 3% of meshes being broken.
  metrics['topology_clean'] = bool(
      nonmanifold_edge_mask.sum() == 0
      and nonmanifold_vertices == 0
      and degenerate.sum() == 0
      and (len(faces) - unique_face_count) == 0)
  metrics.update(boundary_components(boundary_edges, boundary_lengths, bbox_diagonal))
  for kind in ('loop', 'chain', 'branched'):
    metrics[f'boundary_{kind}_edge_ratio'] = metrics[f'boundary_{kind}_edge_count'] / len(unique_edges)
  return metrics


def self_intersection_metrics(mesh: trimesh.Trimesh) -> dict[str, float | int | bool]:
  import open3d as o3d

  open3d_mesh = o3d.geometry.TriangleMesh(
      o3d.utility.Vector3dVector(np.asarray(mesh.vertices, dtype=np.float64)),
      o3d.utility.Vector3iVector(np.asarray(mesh.faces, dtype=np.int32)))
  pairs = np.asarray(open3d_mesh.get_self_intersecting_triangles(), dtype=np.int64)
  intersecting_faces = np.unique(pairs) if pairs.size else np.empty(0, dtype=np.int64)
  return {
      'has_self_intersection': bool(len(intersecting_faces) > 0),
      'self_intersection_pair_count': int(len(pairs)),
      'self_intersecting_face_count': int(len(intersecting_faces)),
      'self_intersecting_face_ratio': len(intersecting_faces) / len(mesh.faces),
  }


def sample_surface(
    mesh: trimesh.Trimesh,
    num_samples: int,
    rng: np.random.Generator,
) -> np.ndarray:
  vertices = np.asarray(mesh.vertices, dtype=np.float64)
  faces = np.asarray(mesh.faces, dtype=np.int64)
  triangles = vertices[faces]
  crosses = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
  double_areas = np.linalg.norm(crosses, axis=1)
  total_double_area = double_areas.sum()
  if total_double_area <= 0:
    raise ValueError('Cannot sample a zero-area mesh.')

  face_indices = rng.choice(len(faces), size=num_samples, p=double_areas / total_double_area)
  selected = triangles[face_indices]
  first_random = np.sqrt(rng.random(num_samples))
  second_random = rng.random(num_samples)
  return (
      (1.0 - first_random)[:, None] * selected[:, 0]
      + (first_random * (1.0 - second_random))[:, None] * selected[:, 1]
      + (first_random * second_random)[:, None] * selected[:, 2])


def threshold_label(threshold: float) -> str:
  return f'{threshold:g}'.replace('.', 'p').replace('-', 'm')


def surface_metrics(
    gt_mesh: trimesh.Trimesh,
    pred_mesh: trimesh.Trimesh,
    config: EvalConfig,
    sample_seed: int,
) -> dict[str, float]:
  """Face-count agreement plus surface precision/recall against the GT.

  Chamfer, Hausdorff, and normal consistency deliberately live in
  tools/compute_mesh_chamfer.py only, so the paper never mixes two distance
  protocols. Distances here stay in the shared unit-sphere frame used by that
  script, which makes --thresholds absolute distances rather than bbox fractions.
  """
  gt_mesh = normalize_mesh(gt_mesh, config.normalization)
  pred_mesh = normalize_mesh(pred_mesh, config.normalization)
  gt_rng = np.random.default_rng(sample_seed)
  pred_rng = np.random.default_rng(sample_seed + 1)
  gt_points = sample_surface(gt_mesh, config.num_samples, gt_rng)
  pred_points = sample_surface(pred_mesh, config.num_samples, pred_rng)

  pred_to_gt, _ = cKDTree(gt_points).query(pred_points, workers=1)
  gt_to_pred, _ = cKDTree(pred_points).query(gt_points, workers=1)

  gt_face_count = len(gt_mesh.faces)
  pred_face_count = len(pred_mesh.faces)
  metrics = {
      'gt_num_faces': gt_face_count,
      'gt_num_vertices': len(gt_mesh.vertices),
      'face_count_ratio_to_gt': pred_face_count / gt_face_count,
      'face_count_abs_rel_error': abs(pred_face_count - gt_face_count) / gt_face_count,
      # Signed split of the face-count error. Vertex-first decoders fail in two
      # opposite ways at once -- over-connection enumerates 3-cliques that are not
      # real faces, under-connection misses faces and leaves holes -- and the
      # absolute error hides both by letting them cancel.
      'face_count_excess_rel': max(pred_face_count - gt_face_count, 0) / gt_face_count,
      'face_count_deficit_rel': max(gt_face_count - pred_face_count, 0) / gt_face_count,
      'face_count_exact_match': bool(pred_face_count == gt_face_count),
  }
  for threshold in config.thresholds:
    precision = float((pred_to_gt < threshold).mean())
    recall = float((gt_to_pred < threshold).mean())
    f_score = 2.0 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    label = threshold_label(threshold)
    metrics[f'surface_precision_at_{label}'] = precision
    metrics[f'surface_recall_at_{label}'] = recall
    metrics[f'surface_fscore_at_{label}'] = f_score
  return metrics


def evaluate_task(task: EvalTask) -> dict[str, Any]:
  pred_mesh = rotate_mesh(load_mesh(task.pred_path), task.rotation)
  metrics: dict[str, Any] = {
      'method': task.method,
      'uid': task.uid,
      'pred_path': str(task.pred_path),
      'gt_path': str(task.gt_path) if task.gt_path is not None else '',
  }
  metrics.update(topology_metrics(pred_mesh, task.config))
  if task.config.compute_self_intersection:
    face_limit = task.config.self_intersection_max_faces
    metrics['self_intersection_face_limit'] = face_limit if face_limit is not None else 0
    if face_limit is not None and len(pred_mesh.faces) > face_limit:
      metrics['self_intersection_evaluated'] = False
      metrics['self_intersection_skipped_by_face_count'] = True
    else:
      metrics['self_intersection_evaluated'] = True
      metrics['self_intersection_skipped_by_face_count'] = False
      metrics.update(self_intersection_metrics(pred_mesh))
  else:
    metrics['self_intersection_evaluated'] = False
    metrics['self_intersection_skipped_by_face_count'] = False
  if task.gt_path is not None:
    gt_mesh = load_mesh(task.gt_path)
    metrics.update(surface_metrics(
        gt_mesh, pred_mesh, task.config, task.config.seed + stable_uid_seed(task.uid)))
  return metrics


def stable_uid_seed(uid: str) -> int:
  return int(uid[:16], 16) % (2 ** 32)


def discover_meshes(
    directory: Path,
    stem_suffix: str,
    pred_glob: str = '*',
    uid_source: str = 'stem',
) -> dict[str, Path]:
  if not directory.is_dir():
    raise FileNotFoundError(f'Mesh directory does not exist: {directory}')
  meshes = {}
  for path in sorted(directory.glob(pred_glob)):
    if not path.is_file() or path.suffix.lower() not in MESH_EXTENSIONS:
      continue
    if uid_source == 'stem':
      uid = path.stem
    elif uid_source == 'parent':
      uid = path.parent.name
    else:
      raise ValueError(f'Unsupported uid_source: {uid_source}')
    if stem_suffix:
      if not uid.endswith(stem_suffix):
        continue
      uid = uid[:-len(stem_suffix)]
    if uid in meshes:
      raise ValueError(f'Duplicate mesh UID {uid} in {directory}')
    meshes[uid] = path
  if not meshes:
    raise ValueError(f'No supported meshes found in {directory}')
  return meshes


def build_gt_index(gt_dir: Path) -> dict[str, Path]:
  return discover_meshes(gt_dir, stem_suffix='')


def load_uid_list(path: Path) -> list[str]:
  """Read a filelist, accepting both bare UIDs and dataset-prefixed tokens."""
  uids = []
  for line in path.read_text().splitlines():
    token = line.strip()
    if token:
      uids.append(Path(token).name)
  if not uids:
    raise ValueError(f'UID list is empty: {path}')
  return uids


def build_tasks(
    method: MethodSpec,
    gt_index: dict[str, Path],
    config: EvalConfig,
    limit: int | None,
    uid_filter: set[str] | None = None,
) -> list[EvalTask]:
  predictions = discover_meshes(method.pred_dir, method.stem_suffix, method.pred_glob, method.uid_source)
  uids = sorted(predictions)
  if uid_filter is not None:
    uids = [uid for uid in uids if uid in uid_filter]
  if limit is not None:
    uids = uids[:limit]
  return [
      EvalTask(
          method=method.name,
          uid=uid,
          pred_path=predictions[uid],
          gt_path=gt_index.get(uid),
          rotation=method.rotation,
          config=config,
      )
      for uid in uids
  ]


def summarize(rows: list[dict[str, Any]]) -> dict[str, dict[str, float | int]]:
  if not rows:
    return {}
  identifier_keys = {'method', 'uid', 'pred_path', 'gt_path'}
  metric_keys = sorted(set().union(*(row.keys() for row in rows)) - identifier_keys)
  summary = {}
  for key in metric_keys:
    values = np.asarray([float(row[key]) for row in rows if key in row], dtype=np.float64)
    summary[key] = {
        'count': len(values),
        'mean': float(values.mean()),
        'median': float(np.median(values)),
        'p05': float(np.quantile(values, 0.05)),
        'p95': float(np.quantile(values, 0.95)),
        'min': float(values.min()),
        'max': float(values.max()),
    }
  return summary


def write_per_mesh_csv(path: Path, rows: list[dict[str, Any]]) -> None:
  identifier_keys = ['method', 'uid', 'pred_path', 'gt_path']
  metric_keys = sorted(set().union(*(row.keys() for row in rows)) - set(identifier_keys)) if rows else []
  with path.open('w', newline='') as file:
    writer = csv.DictWriter(file, fieldnames=identifier_keys + metric_keys)
    writer.writeheader()
    writer.writerows(rows)


def collect_rows(
    tasks: list[EvalTask],
    num_workers: int,
    desc: str,
    partial_path: Path,
) -> list[dict[str, Any]]:
  rows = []
  with partial_path.open('w') as partial_file:
    if num_workers == 1:
      iterator = (evaluate_task(task) for task in tasks)
      for row in tqdm(iterator, total=len(tasks), desc=desc):
        rows.append(row)
        partial_file.write(json.dumps(row, sort_keys=True) + '\n')
        partial_file.flush()
    else:
      with Pool(num_workers) as pool:
        for row in tqdm(pool.imap_unordered(evaluate_task, tasks), total=len(tasks), desc=desc):
          rows.append(row)
          partial_file.write(json.dumps(row, sort_keys=True) + '\n')
          partial_file.flush()
  rows.sort(key=lambda row: row['uid'])
  return rows


def write_summary_csv(
    path: Path,
    summaries: dict[str, dict[str, dict[str, dict[str, float | int]]]],
) -> None:
  fieldnames = ['cohort', 'method', 'metric', 'count', 'mean', 'median', 'p05', 'p95', 'min', 'max']
  with path.open('w', newline='') as file:
    writer = csv.DictWriter(file, fieldnames=fieldnames)
    writer.writeheader()
    for cohort, method_summaries in summaries.items():
      for method, metrics in method_summaries.items():
        for metric, stats in metrics.items():
          writer.writerow({'cohort': cohort, 'method': method, 'metric': metric, **stats})


KEY_SUMMARY_GROUPS = (
    ('structural defects', (
        'topology_clean',
        'nonmanifold_edge_ratio',
        'nonmanifold_vertex_ratio',
        'degenerate_face_ratio',
        'duplicate_face_ratio',
        'unused_vertex_ratio',
        'inconsistent_winding_edge_ratio',
    )),
    ('open boundary', (
        'watertight',
        'boundary_edge_ratio',
        'boundary_loop_edge_ratio',
        'boundary_chain_edge_ratio',
        'boundary_branched_edge_ratio',
        'boundary_length_over_bbox',
        'boundary_component_count',
        'boundary_loop_count',
        'boundary_chain_count',
        'boundary_branched_component_count',
        'max_boundary_component_length_over_bbox',
    )),
    ('fragmentation', (
        'connected_component_count',
        'largest_component_face_ratio',
        'largest_component_area_ratio',
    )),
    ('triangle quality', (
        'triangle_quality_mean',
        'triangle_quality_median',
        'triangle_quality_p05',
        'sliver_face_ratio',
        'self_intersecting_face_ratio',
    )),
    ('mesh size', (
        'num_vertices',
        'num_faces',
        'face_count_ratio_to_gt',
        'face_count_abs_rel_error',
        'face_count_excess_rel',
        'face_count_deficit_rel',
        'face_count_exact_match',
    )),
    ('surface coverage', (
        'surface_precision_at_0p005',
        'surface_recall_at_0p005',
        'surface_fscore_at_0p005',
    )),
)


def print_key_summary(
    method: str,
    rows: list[dict[str, Any]],
    summary: dict[str, dict[str, float | int]],
) -> None:
  num_pairs = sum(bool(row['gt_path']) for row in rows)
  print(f'\n[{method}] topology_meshes={len(rows)}, surface_pairs={num_pairs}')
  for group_name, metrics in KEY_SUMMARY_GROUPS:
    present = [metric for metric in metrics if metric in summary]
    if not present:
      continue
    print(f'  -- {group_name}')
    for metric in present:
      stats = summary[metric]
      print(f'    {metric}: mean={stats["mean"]:.8g}, median={stats["median"]:.8g}')


def main() -> None:
  args = parse_args()
  method_specs = {
      'lato': MethodSpec(
          name='lato', pred_dir=args.lato_dir, stem_suffix='_recon',
          pred_glob='*', uid_source='stem',
          rotation=tuple(args.lato_rotation)),
      'lato2': MethodSpec(
          name='lato2', pred_dir=args.lato2_dir, stem_suffix='_pred',
          pred_glob='*_pred.obj', uid_source='stem',
          rotation=tuple(args.lato2_rotation)),
      'meshflow': MethodSpec(
          name='meshflow', pred_dir=args.meshflow_dir, stem_suffix='',
          pred_glob='*', uid_source='stem',
          rotation=tuple(args.meshflow_rotation)),
      'octreemesh': MethodSpec(
          name='octreemesh', pred_dir=args.octreemesh_dir, stem_suffix='',
          pred_glob=args.octreemesh_glob, uid_source='parent',
          rotation=tuple(args.octreemesh_rotation)),
  }
  unknown_methods = sorted(set(args.methods) - set(method_specs))
  if unknown_methods:
    raise ValueError(f'Unknown methods: {unknown_methods}. Available: {sorted(method_specs)}')
  config = EvalConfig(
      num_samples=args.num_samples,
      thresholds=tuple(args.thresholds),
      normalization=args.normalization,
      degenerate_area_epsilon=args.degenerate_area_epsilon,
      sliver_threshold=args.sliver_threshold,
      compute_self_intersection=not args.skip_self_intersection,
      self_intersection_max_faces=args.self_intersection_max_faces or None,
      seed=args.seed,
  )
  gt_index = build_gt_index(args.gt_dir)
  args.output_dir.mkdir(parents=True, exist_ok=True)

  benchmark_uids = load_uid_list(args.uid_list) if args.uid_list else None
  uid_filter = set(benchmark_uids) if benchmark_uids else None
  coverage = {}
  if benchmark_uids is not None:
    for method_name in args.methods:
      spec = method_specs[method_name]
      produced = set(discover_meshes(
          spec.pred_dir, spec.stem_suffix, spec.pred_glob, spec.uid_source))
      covered = sorted(uid for uid in benchmark_uids if uid in produced)
      missing = sorted(uid for uid in benchmark_uids if uid not in produced)
      coverage[method_name] = {
          'benchmark_uids': len(benchmark_uids),
          'covered': len(covered),
          'missing': len(missing),
          'coverage_ratio': len(covered) / len(benchmark_uids),
      }
      (args.output_dir / f'{method_name}_missing_uids.txt').write_text(
          ''.join(f'{uid}\n' for uid in missing))
    if args.require_all_methods:
      for method_name in args.methods:
        spec = method_specs[method_name]
        produced = set(discover_meshes(
            spec.pred_dir, spec.stem_suffix, spec.pred_glob, spec.uid_source))
        uid_filter &= produced
      (args.output_dir / 'intersection_uids.txt').write_text(
          ''.join(f'{uid}\n' for uid in sorted(uid_filter)))
    print('\n=== coverage against --uid-list ===')
    for method_name, stats in coverage.items():
      print(f'  {method_name}: {stats["covered"]}/{stats["benchmark_uids"]} '
            f'({stats["coverage_ratio"]:.4f}), missing={stats["missing"]}')
    if args.require_all_methods:
      print(f'  intersection of all methods: {len(uid_filter)} uids')

  all_rows = {}
  all_summaries = {}
  paired_summaries = {}
  for method_name in args.methods:
    tasks = build_tasks(method_specs[method_name], gt_index, config, args.limit, uid_filter)
    rows = collect_rows(
        tasks, args.num_workers, f'Evaluating {method_name}',
        args.output_dir / f'{method_name}_partial.jsonl')
    all_rows[method_name] = rows
    paired_rows = [row for row in rows if row['gt_path']]
    all_summaries[method_name] = summarize(rows)
    paired_summaries[method_name] = summarize(paired_rows)
    write_per_mesh_csv(args.output_dir / f'{method_name}_per_mesh.csv', rows)
    unpaired_uids = [row['uid'] for row in rows if not row['gt_path']]
    (args.output_dir / f'{method_name}_unpaired_uids.txt').write_text(
        ''.join(f'{uid}\n' for uid in unpaired_uids))
    print_key_summary(method_name, rows, all_summaries[method_name])

  summaries = {'all_predictions': all_summaries, 'paired_predictions': paired_summaries}
  write_summary_csv(args.output_dir / 'summary.csv', summaries)
  report = {
      'config': {
          'gt_dir': str(args.gt_dir),
          'uid_list': str(args.uid_list) if args.uid_list else None,
          'require_all_methods': args.require_all_methods,
          'num_samples': args.num_samples,
          'thresholds_over_gt_bbox': args.thresholds,
          'normalization': args.normalization,
          'degenerate_area_epsilon': args.degenerate_area_epsilon,
          'sliver_threshold': args.sliver_threshold,
          'self_intersection': not args.skip_self_intersection,
          'self_intersection_max_faces': args.self_intersection_max_faces,
          'seed': args.seed,
      },
      'num_topology_meshes': {method: len(rows) for method, rows in all_rows.items()},
      'num_surface_pairs': {
          method: sum(bool(row['gt_path']) for row in rows) for method, rows in all_rows.items()},
      'coverage': coverage,
      'summary': summaries,
  }
  with (args.output_dir / 'summary.json').open('w') as file:
    json.dump(report, file, indent=2)
  print(f'\nSaved evaluation results to {args.output_dir}')


if __name__ == '__main__':
  main()
