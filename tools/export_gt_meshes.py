"""Export GT meshes from mesh_dumps pickles for baseline evaluation.

Concatenates all objects in a dump, applies the same cleanup and bounding-sphere
normalization that MeshFlow's `Mesh.preprocess()` / `Mesh.normalize()` use, so the
exported GT matches the meshes fed to the baselines.
"""
import argparse
import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import trimesh
from tqdm import tqdm


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--filelist', type=Path, required=True)
  parser.add_argument(
      '--root', type=Path, default=Path('data/Objaverse'),
      help='Objaverse root; dumps are read from <root>/<subset>/mesh_dumps/<uid>.pickle.')
  parser.add_argument('--output-dir', type=Path, required=True)
  parser.add_argument('--num-workers', type=int, default=16)
  parser.add_argument('--overwrite', action='store_true')
  return parser.parse_args()


def load_dump_mesh(pickle_path: Path) -> trimesh.Trimesh:
  with pickle_path.open('rb') as f:
    dump = pickle.load(f)

  vertices = []
  faces = []
  start = 0
  for obj in dump['objects']:
    if obj['vertices'].size == 0 or obj['faces'].size == 0:
      continue
    vertices.append(obj['vertices'])
    faces.append(obj['faces'] + start)
    start += len(obj['vertices'])

  if not vertices:
    raise ValueError(f'Mesh dump has no non-empty objects: {pickle_path}')

  return trimesh.Trimesh(
      vertices=np.concatenate(vertices, axis=0),
      faces=np.concatenate(faces, axis=0),
      process=False)


def preprocess_mesh(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
  """Mirror meshflow Mesh.preprocess(): weld vertices, drop degenerate/duplicate faces."""
  mesh.process()
  mesh.merge_vertices(merge_tex=True, merge_norm=True)
  mesh.update_faces(mesh.nondegenerate_faces())
  mesh.update_faces(mesh.unique_faces())
  mesh.remove_unreferenced_vertices()
  return mesh


def normalize_bsphere(mesh: trimesh.Trimesh, size: float = 2.0) -> trimesh.Trimesh:
  vertices = np.asarray(mesh.vertices, dtype=np.float64)
  center = (vertices.min(axis=0) + vertices.max(axis=0)) * 0.5
  centered = vertices - center
  radius = np.linalg.norm(centered, axis=1).max()
  return trimesh.Trimesh(
      vertices=centered * (size / (radius * 2.0)),
      faces=np.asarray(mesh.faces, dtype=np.int64),
      process=False)


def export_one(task: tuple[str, Path, Path, bool]) -> tuple[str, str]:
  token, root, output_dir, overwrite = task
  subset, uid = token.rsplit('/', 1)
  output_path = output_dir / f'{uid}.ply'
  if output_path.is_file() and not overwrite:
    return token, 'skipped'

  try:
    mesh = load_dump_mesh(root / subset / 'mesh_dumps' / f'{uid}.pickle')
    mesh = normalize_bsphere(preprocess_mesh(mesh))
    mesh.export(output_path)
  except Exception as exc:
    return token, f'failed: {type(exc).__name__}: {exc}'
  return token, 'exported'


def main() -> None:
  args = parse_args()
  tokens = [
      line.strip() for line in args.filelist.read_text(encoding='utf-8').splitlines()
      if line.strip() and not line.startswith('#')
  ]
  args.output_dir.mkdir(parents=True, exist_ok=True)

  tasks = [(token, args.root, args.output_dir, args.overwrite) for token in tokens]
  counts = {'exported': 0, 'skipped': 0, 'failed': 0}
  failures = []
  with ProcessPoolExecutor(max_workers=args.num_workers) as pool:
    for token, status in tqdm(pool.map(export_one, tasks, chunksize=8), total=len(tasks), ncols=100):
      if status.startswith('failed'):
        counts['failed'] += 1
        failures.append(f'{token}\t{status}')
      else:
        counts[status] += 1

  print(f'{counts} output_dir={args.output_dir}')
  if failures:
    failure_path = args.output_dir.parent / f'{args.output_dir.name}_failures.txt'
    failure_path.write_text(''.join(line + '\n' for line in failures), encoding='utf-8')
    print(f'Wrote {len(failures)} failures to {failure_path}')


if __name__ == '__main__':
  main()
