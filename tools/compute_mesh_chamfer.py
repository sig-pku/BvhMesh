import argparse
from functools import partial
import json
from multiprocessing import Pool
import os
import pickle
from pathlib import Path

if 'MPLCONFIGDIR' not in os.environ:
  mplconfig_dir = Path('/tmp/octreemesh-mplconfig')
  mplconfig_dir.mkdir(parents=True, exist_ok=True)
  os.environ['MPLCONFIGDIR'] = str(mplconfig_dir)

import numpy as np
from scipy.spatial import cKDTree
from tqdm import tqdm
import trimesh
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(
      description='Sample points from training meshes and reconstructed meshes, then compute '
                  'Chamfer-L1/L2, sampled Hausdorff distance, normal consistency, and mesh counts.')
  parser.add_argument(
      '--filelist',
      type=Path,
      default=Path('data/Objaverse/filelist/Toys4k.txt'),
      help='Filelist whose entries follow the dataset token format, e.g. Toys4k/<uid>.')
  parser.add_argument(
      '--train-template',
      type=str,
      default='data/Objaverse/%s/mesh_dumps/%s.pickle',
      help='Training mesh path template aligned with dataset loading.')
  parser.add_argument(
      '--recon-template',
      type=str,
      required=True,
      help='Reconstructed mesh path template aligned with filelist tokens.')
  parser.add_argument(
      '--num-samples',
      type=int,
      default=100000,
      help='Number of surface points sampled from each mesh.')
  parser.add_argument(
      '--seed',
      type=int,
      default=0,
      help='Random seed for trimesh surface sampling.')
  parser.add_argument(
      '--recon-rotation',
      type=float,
      nargs=3,
      default=[0.0, 0.0, 0.0],
      metavar=('RX', 'RY', 'RZ'),
      help='Euler rotation in degrees applied to reconstructed meshes to align them with the '
           'training (ground-truth) coordinate frame.')
  parser.add_argument(
      '--limit',
      type=int,
      default=None,
      help='Only evaluate the first N entries from the filelist.')
  parser.add_argument(
      '--viz-dir',
      type=Path,
      default=None,
      help='Optional directory to save GT/reconstruction comparison renders.')
  parser.add_argument(
      '--viz-limit',
      type=int,
      default=None,
      help='Only save the first N visualization pairs when --viz-dir is set.')
  parser.add_argument(
      '--num-workers',
      type=int,
      default=1,
      help='Number of worker processes used for mesh metric evaluation.')
  parser.add_argument(
      '--output-json',
      type=Path,
      default=None,
      help='Optional path to save the summary and per-mesh results.')
  return parser.parse_args()


def read_filelist(path: Path, limit: int | None = None) -> list[str]:
  tokens = []
  with path.open('r') as f:
    for line in f:
      token = line.strip()
      if not token or token.startswith('#'):
        continue
      tokens.append(token)
      if limit is not None and len(tokens) >= limit:
        break
  return tokens


def token_to_uid(token: str) -> str:
  return token.split('/')[-1]


def token_to_path(token: str, template: str) -> Path:
  parts = tuple(token.split('/'))
  uid = token_to_uid(token)
  num_placeholders = template.count('%s')
  if num_placeholders == 1:
    return Path(template % uid)
  if num_placeholders == len(parts):
    return Path(template % parts)
  raise ValueError(f'Unsupported template format: {template}')


def ensure_mesh(mesh: trimesh.Trimesh | trimesh.Scene) -> trimesh.Trimesh:
  if isinstance(mesh, trimesh.Scene):
    mesh = mesh.dump(concatenate=True)
  if not isinstance(mesh, trimesh.Trimesh):
    raise TypeError(f'Unsupported mesh type: {type(mesh)}')
  if mesh.faces.shape[0] == 0:
    raise ValueError('Mesh has no faces.')
  return mesh


def load_pickle_mesh(path: Path) -> trimesh.Trimesh:
  with path.open('rb') as f:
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
    raise ValueError(f'No valid mesh objects found in {path}')

  return trimesh.Trimesh(
      vertices=np.concatenate(vertices, axis=0),
      faces=np.concatenate(faces, axis=0),
      process=False)


def load_mesh(path: Path) -> trimesh.Trimesh:
  if path.suffix == '.pickle':
    mesh = load_pickle_mesh(path)
  else:
    mesh = trimesh.load(path, force='mesh', process=False)
  return ensure_mesh(mesh)


def rotate_mesh(mesh: trimesh.Trimesh, rotation_deg: list[float]) -> trimesh.Trimesh:
  if np.allclose(rotation_deg, 0.0):
    return mesh.copy()

  rotated = mesh.copy()
  transform = trimesh.transformations.euler_matrix(
      *np.deg2rad(np.asarray(rotation_deg)), axes='sxyz')
  rotated.apply_transform(transform)
  return rotated


def scale_to_unit_sphere(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
  centered = np.asarray(mesh.vertices) - mesh.bounding_box.centroid
  radius = np.max(np.linalg.norm(centered, axis=1))
  if radius <= 0:
    raise ValueError('Mesh radius must be positive.')
  return trimesh.Trimesh(
      vertices=centered / radius,
      faces=np.asarray(mesh.faces),
      process=False)


def preprocess_train_mesh(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
  mesh = scale_to_unit_sphere(mesh)
  return ensure_mesh(mesh)


def preprocess_recon_mesh(mesh: trimesh.Trimesh, rotation_deg: list[float]) -> trimesh.Trimesh:
  mesh = rotate_mesh(mesh, rotation_deg)
  mesh = scale_to_unit_sphere(mesh)
  return ensure_mesh(mesh)


def sample_surface(mesh: trimesh.Trimesh, num_samples: int) -> tuple[np.ndarray, np.ndarray]:
  points, face_indices = trimesh.sample.sample_surface(mesh, num_samples)
  normals = np.asarray(mesh.face_normals[face_indices], dtype=np.float64)
  return np.asarray(points, dtype=np.float64), normals


def sample_points(mesh: trimesh.Trimesh, num_samples: int) -> np.ndarray:
  points, _ = sample_surface(mesh, num_samples)
  return points


def setup_axes(ax: Axes, elev: float, azim: float) -> None:
  ax.view_init(elev=elev, azim=azim)
  ax.set_xlim(-1.05, 1.05)
  ax.set_ylim(-1.05, 1.05)
  ax.set_zlim(-1.05, 1.05)
  ax.set_box_aspect((1.0, 1.0, 1.0))
  ax.set_axis_off()


def draw_mesh(ax: Axes, mesh: trimesh.Trimesh, color: str) -> None:
  faces = np.asarray(mesh.faces, dtype=np.int64)
  vertices = np.asarray(mesh.vertices, dtype=np.float64)
  poly = Poly3DCollection(vertices[faces], facecolor=color, edgecolor='none', linewidths=0.0)
  ax.add_collection3d(poly)


def save_comparison_figure(train_mesh: trimesh.Trimesh, recon_mesh: trimesh.Trimesh, output_path: Path) -> None:
  views = [
      ('front', 15.0, 0.0),
      ('right', 15.0, 90.0),
      ('top', 90.0, 0.0),
      ('iso', 25.0, 45.0),
  ]

  fig, axes = plt.subplots(
      nrows=len(views),
      ncols=2,
      figsize=(8.0, 12.0),
      subplot_kw={'projection': '3d'},
      constrained_layout=True,
  )
  fig.patch.set_facecolor('white')

  for row, (view_name, elev, azim) in enumerate(views):
    for col, (mesh, title, color) in enumerate((
        (train_mesh, 'GT', '#9a9a9a'),
        (recon_mesh, 'Recon', '#7f7f7f'),
    )):
      ax = axes[row, col]
      draw_mesh(ax, mesh, color)
      setup_axes(ax, elev, azim)
      ax.set_title(f'{title} | {view_name}', fontsize=10, pad=4)

  output_path.parent.mkdir(parents=True, exist_ok=True)
  fig.savefig(output_path, dpi=220, bbox_inches='tight', pad_inches=0.02)
  plt.close(fig)


def surface_metrics(
    points_a: np.ndarray,
    normals_a: np.ndarray,
    points_b: np.ndarray,
    normals_b: np.ndarray,
) -> dict[str, float]:
  tree_a = cKDTree(points_a)
  tree_b = cKDTree(points_b)

  dist_a_to_b, nearest_b = tree_b.query(points_a)
  dist_b_to_a, nearest_a = tree_a.query(points_b)
  mean_a_to_b = float(dist_a_to_b.mean())
  mean_b_to_a = float(dist_b_to_a.mean())
  normal_a_to_b = np.abs(np.einsum('ij,ij->i', normals_a, normals_b[nearest_b]))
  normal_b_to_a = np.abs(np.einsum('ij,ij->i', normals_b, normals_a[nearest_a]))

  return {
      'chamfer': mean_a_to_b + mean_b_to_a,
      'chamfer_l1': 0.5 * (mean_a_to_b + mean_b_to_a),
      'chamfer_l2': float(0.5 * (np.mean(dist_a_to_b ** 2) + np.mean(dist_b_to_a ** 2))),
      'a_to_b': mean_a_to_b,
      'b_to_a': mean_b_to_a,
      'hausdorff': float(max(dist_a_to_b.max(), dist_b_to_a.max())),
      'normal_consistency': float(0.5 * (normal_a_to_b.mean() + normal_b_to_a.mean())),
  }


def chamfer_distance(points_a: np.ndarray, points_b: np.ndarray) -> tuple[float, float, float]:
  tree_a = cKDTree(points_a)
  tree_b = cKDTree(points_b)
  dist_a_to_b = tree_b.query(points_a)[0]
  dist_b_to_a = tree_a.query(points_b)[0]
  mean_a_to_b = float(dist_a_to_b.mean())
  mean_b_to_a = float(dist_b_to_a.mean())
  return (mean_a_to_b + mean_b_to_a), mean_a_to_b, mean_b_to_a


def evaluate_pair(
    item: dict,
    num_samples: int,
    recon_rotation: list[float],
    base_seed: int | None = None) -> dict:
  if base_seed is not None:
    np.random.seed(base_seed + item['index'])

  train_mesh = preprocess_train_mesh(load_mesh(Path(item['train_path'])))
  recon_mesh = preprocess_recon_mesh(
      load_mesh(Path(item['recon_path'])),
      rotation_deg=recon_rotation)

  train_points, train_normals = sample_surface(train_mesh, num_samples)
  recon_points, recon_normals = sample_surface(recon_mesh, num_samples)
  metrics = surface_metrics(recon_points, recon_normals, train_points, train_normals)

  return {
      'index': item['index'],
      'token': item['token'],
      'uid': item['uid'],
      'chamfer': metrics['chamfer'],
      'chamfer_l1': metrics['chamfer_l1'],
      'chamfer_l2': metrics['chamfer_l2'],
      'recon_to_train': metrics['a_to_b'],
      'train_to_recon': metrics['b_to_a'],
      'hausdorff': metrics['hausdorff'],
      'normal_consistency': metrics['normal_consistency'],
      'num_samples': num_samples,
      'train_vertices': int(train_mesh.vertices.shape[0]),
      'train_faces': int(train_mesh.faces.shape[0]),
      'recon_vertices': int(recon_mesh.vertices.shape[0]),
      'recon_faces': int(recon_mesh.faces.shape[0]),
  }


def summarize_metric(results: list[dict], metric: str) -> dict[str, float]:
  values = np.asarray([row[metric] for row in results], dtype=np.float64)
  return {
      f'{metric}_mean': float(values.mean()),
      f'{metric}_median': float(np.median(values)),
      f'{metric}_std': float(values.std()),
      f'{metric}_min': float(values.min()),
      f'{metric}_max': float(values.max()),
  }


def summarize_counts(values: list[int]) -> dict:
  counts = np.asarray(values, dtype=np.float64)
  return {
      'mean': float(counts.mean()),
      'median': float(np.median(counts)),
      'std': float(counts.std()),
      'min': int(counts.min()),
      'max': int(counts.max()),
      'total': int(counts.sum()),
  }


def summarize_mesh_stats(results: list[dict]) -> dict:
  return {
      'train_vertices': summarize_counts([row['train_vertices'] for row in results]),
      'train_faces': summarize_counts([row['train_faces'] for row in results]),
      'recon_vertices': summarize_counts([row['recon_vertices'] for row in results]),
      'recon_faces': summarize_counts([row['recon_faces'] for row in results]),
  }


def write_json(path: Path, payload: dict) -> None:
  path.parent.mkdir(parents=True, exist_ok=True)
  with path.open('w') as f:
    json.dump(payload, f, indent=2)


def main() -> None:
  args = parse_args()
  np.random.seed(args.seed)

  tokens = read_filelist(args.filelist, args.limit)
  matched = []
  missing_train = []
  missing_recon = []

  for index, token in enumerate(tokens):
    uid = token_to_uid(token)
    train_path = token_to_path(token, args.train_template)
    recon_path = token_to_path(token, args.recon_template)

    if not train_path.exists():
      missing_train.append(token)
      continue
    if not recon_path.exists():
      missing_recon.append(token)
      continue

    matched.append({
        'index': index,
        'token': token,
        'uid': uid,
        'train_path': str(train_path),
        'recon_path': str(recon_path),
    })

  if not matched:
    raise RuntimeError('No matched train/reconstruction mesh pairs were found.')

  viz_dir = args.viz_dir
  if viz_dir is not None:
    viz_dir.mkdir(parents=True, exist_ok=True)

  viz_count = 0
  results = []
  if args.num_workers == 1:
    iterator = tqdm(matched, desc='Mesh metrics', ncols=100)
    for item in iterator:
      row = evaluate_pair(item, args.num_samples, args.recon_rotation)
      results.append(row)
      iterator.set_postfix(chamfer_l1=f"{row['chamfer_l1']:.6f}")

      if viz_dir is not None and (args.viz_limit is None or viz_count < args.viz_limit):
        train_mesh = preprocess_train_mesh(load_mesh(Path(item['train_path'])))
        recon_mesh = preprocess_recon_mesh(
            load_mesh(Path(item['recon_path'])),
            rotation_deg=args.recon_rotation)
        save_comparison_figure(train_mesh, recon_mesh, viz_dir / f"{item['uid']}.png")
        viz_count += 1
  else:
    worker = partial(
        evaluate_pair,
        num_samples=args.num_samples,
        recon_rotation=args.recon_rotation,
        base_seed=args.seed)
    with Pool(args.num_workers) as pool:
      iterator = tqdm(
          pool.imap_unordered(worker, matched),
          total=len(matched),
          desc='Mesh metrics',
          ncols=100)
      for row in iterator:
        results.append(row)
        iterator.set_postfix(chamfer_l1=f"{row['chamfer_l1']:.6f}")
    results.sort(key=lambda row: row['index'])

  for row in results:
    row.pop('index')

  summary = {
      'num_filelist_entries': len(tokens),
      'num_matched_pairs': len(matched),
      'num_missing_train': len(missing_train),
      'num_missing_recon': len(missing_recon),
      'num_evaluated': len(results),
      'num_workers': args.num_workers,
      'mesh_stats': summarize_mesh_stats(results),
  }
  summary.update({
      'num_samples': args.num_samples,
      'normalize_train': True,
      'normalize_recon': True,
      'recon_rotation': [float(x) for x in args.recon_rotation],
      'chamfer_l1_reduction': 'mean_of_directional_means',
      'hausdorff_is_sampled': True,
      'normal_consistency_uses_absolute_cosine': True,
  })
  for metric in ('chamfer', 'chamfer_l1', 'chamfer_l2', 'hausdorff', 'normal_consistency'):
    summary.update(summarize_metric(results, metric))
  if viz_dir is not None:
    summary['viz_dir'] = str(viz_dir)
    summary['viz_count'] = viz_count

  print(json.dumps(summary, indent=2))
  if args.output_json is not None:
    write_json(args.output_json, {'summary': summary, 'results': results})
  if missing_train:
    print(f'missing_train_example: {missing_train[:5]}')
  if missing_recon:
    print(f'missing_recon_example: {missing_recon[:5]}')


if __name__ == '__main__':
  main()
