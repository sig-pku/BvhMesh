"""Evaluate local area-capacitated mesh matching, with built-in numerical tests.

For nearby sample pairs maximize C=sum(t_ij), subject to outgoing/incoming mass
not exceeding each sample's true triangle area. P=C/A_pred; R=C/A_gt.
Duplicate geometry retains its area. No separate unit-mass normalization.

Commands: evaluate, self-test, report. Run from the repository root.
Dependencies: numpy, scipy, trimesh, igraph; report additionally uses matplotlib.
The solver is exact on the sampled graph; continuous surface matching is an
approximation. Neither 1-P nor capacity shortfall is an exact overlap ratio.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
import json
from pathlib import Path
import time

import igraph as ig
import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import qmc
import trimesh


def load_normalized(path: str | Path) -> tuple[np.ndarray, dict]:
  mesh = trimesh.load(path, force='mesh', process=False)
  v = np.asarray(mesh.vertices, dtype=np.float64)
  f = np.asarray(mesh.faces, dtype=np.int64)
  center = (v.min(axis=0) + v.max(axis=0)) * 0.5
  radius = np.linalg.norm(v-center, axis=1).max()
  if not np.isfinite(v).all() or radius <= 0 or not len(f):
    raise ValueError(f'Invalid mesh: {path}')
  return (v-center)[f] / radius, {'faces': len(f), 'center': center.tolist(), 'radius': float(radius)}


def uid_seed(uid: str) -> int:
  return int.from_bytes(hashlib.sha256(uid.encode()).digest()[:4], 'little')


def sample_triangles(triangles: np.ndarray, target: int, seed: int) -> tuple:
  """Stratified area quadrature: >=1 sample per positive-area face.

  Face weights sum to exact mesh area, including duplicate faces. Points use
  scrambled low-discrepancy barycentric coordinates; allocating ceil(N*A_i/A)
  samples avoids dropping tiny faces and adds at most one sample per face.
  """
  area = np.linalg.norm(np.cross(triangles[:, 1]-triangles[:, 0],
                 triangles[:, 2]-triangles[:, 0]), axis=1) * 0.5
  positive = area > 0
  if not np.isfinite(area).all() or area.sum() <= 0:
    raise ValueError('Mesh has no finite positive surface area')
  face_ids = np.flatnonzero(positive)
  counts = np.ceil(target * area[positive] / area.sum()).astype(np.int64)
  ids = np.repeat(face_ids, counts)
  # A global scrambled Halton sequence; contiguous samples assigned per face.
  uv = qmc.Halton(2, scramble=True, seed=seed).random(len(ids))
  root = np.sqrt(uv[:, 0])
  bary = np.column_stack((1-root, root*(1-uv[:, 1]), root*uv[:, 1]))
  points = np.einsum('ni,nij->nj', bary, triangles[ids])
  masses = np.repeat(area[positive]/counts, counts)
  return points, masses, {'area': float(area.sum()), 'samples': len(ids),
             'zero_area_faces': int((~positive).sum())}


def radius_edges(pred: np.ndarray, gt: np.ndarray, tau: float) -> tuple:
  pairs = cKDTree(pred).sparse_distance_matrix(cKDTree(gt), tau, output_type='coo_matrix')
  return pairs.row.astype(np.int64), pairs.col.astype(np.int64), pairs.data


def capacity_score(pred_mass: np.ndarray, gt_mass: np.ndarray, rows: np.ndarray,
                   cols: np.ndarray) -> dict:
  """Maximum matched area, plus an explicitly graph-based support diagnostic."""
  npred, ngt = len(pred_mass), len(gt_mass)
  total_pred, total_gt = float(pred_mass.sum()), float(gt_mass.sum())
  upper = min(total_pred, total_gt)
  source, sink = npred+ngt, npred+ngt+1
  pactive = np.unique(rows)
  gactive = np.unique(cols)
  psupport = float(pred_mass[pactive].sum())
  gsupport = float(gt_mass[gactive].sum())
  if len(rows):
    edges = np.vstack((np.column_stack((np.full(len(pactive), source), pactive)),
             np.column_stack((rows, npred+cols)),
             np.column_stack((npred+gactive, np.full(len(gactive), sink)))))
    capacity = np.concatenate((pred_mass[pactive], np.full(len(rows), upper), gt_mass[gactive]))
    graph = ig.Graph(n=sink+1, edges=edges, directed=True)
    matched = float(graph.maxflow_value(source, sink, capacity=capacity.tolist()))
  else:
    matched = 0.0
  tol = 1e-8 * max(total_gt, total_pred)
  if matched < -tol or matched > upper+tol:
    raise ArithmeticError(f'Invalid max flow: {matched}, bound={upper}')
  matched = float(np.clip(matched, 0.0, upper))
  precision, recall = matched/total_pred, matched/total_gt
  return {'precision': precision, 'recall': recall,
      'f1': 2*matched/(total_pred+total_gt), 'matched_area': matched,
      'pred_area': total_pred, 'gt_area': total_gt, 'area_ratio': total_pred/total_gt,
      'unmatched_pred_fraction': 1-precision, 'unmatched_gt_fraction': 1-recall,
      'pred_without_sample_neighbor': 1-psupport/total_pred,
      'gt_without_sample_neighbor': 1-gsupport/total_gt,
      'pred_capacity_shortfall': max(0.0, (psupport-matched)/total_pred),
      'gt_capacity_shortfall': max(0.0, (gsupport-matched)/total_gt),
      'candidate_edges': len(rows)}


def compare_samples(pred: np.ndarray, pmass: np.ndarray, gt: np.ndarray,
                    gmass: np.ndarray, thresholds: list[float]) -> dict:
  start = time.perf_counter()
  rows, cols, distance = radius_edges(pred, gt, max(thresholds))
  build_seconds = time.perf_counter()-start
  results = {}
  for threshold in thresholds:
    begin = time.perf_counter()
    keep = distance <= threshold
    metrics = capacity_score(pmass, gmass, rows[keep], cols[keep])
    metrics['solve_seconds'] = time.perf_counter()-begin
    metrics['build_seconds'] = build_seconds
    results[str(threshold)] = metrics
  return results


def work(task: tuple) -> list[dict]:
  row, samples, density, max_samples, thresholds, methods, control = task
  seed = uid_seed(row['uid'])
  gt_tri, gt_normalization = load_normalized(row['gt'])
  def sample_count(tri):
    area = np.linalg.norm(np.cross(tri[:,1]-tri[:,0], tri[:,2]-tri[:,0]), axis=1).sum()/2
    target = max(2000, int(np.ceil(area*density))) if density else samples
    return min(target, max_samples) if max_samples else target
  gp, gm, gt_stats = sample_triangles(gt_tri, sample_count(gt_tri), seed)
  results = []
  for method in methods + (['gt_control'] if control else []):
    begin = time.perf_counter()
    if method == 'gt_control':
      tri, normalization = gt_tri, gt_normalization
    else:
      tri, normalization = load_normalized(row[method])
    pp, pm, stats = sample_triangles(tri, sample_count(tri), seed+1)
    metrics = compare_samples(pp, pm, gp, gm, thresholds)
    results.append({'uid': row['uid'], 'method': method, 'target_samples': samples,
                    'density': density, 'max_samples': max_samples,
            'gt_path': row['gt'], 'pred_path': row.get(method, row['gt']),
            'normalization': normalization, 'gt_normalization': gt_normalization,
            'pred_sampling': stats, 'gt_sampling': gt_stats,
            'metrics': metrics, 'seconds': time.perf_counter()-begin})
  return results


def summarize(records: list[dict], out: Path, config: dict) -> None:
  flat = []
  for record in records:
    for tau, metrics in record['metrics'].items():
      flat.append({'uid': record['uid'], 'method': record['method'], 'threshold': float(tau),
            'pred_faces': record['normalization']['faces'],
            'gt_faces': record['gt_normalization']['faces'],
            'pred_samples': record['pred_sampling']['samples'],
            'gt_samples': record['gt_sampling']['samples'], **metrics})
  flat.sort(key=lambda r:(r['method'],r['uid'],r['threshold']))
  with (out/'per_mesh.csv').open('w') as file:
    writer = csv.DictWriter(file, fieldnames=list(flat[0]))
    writer.writeheader()
    writer.writerows(flat)
  summary = []
  keys = ['precision','recall','f1','area_ratio','unmatched_pred_fraction','unmatched_gt_fraction',
      'pred_without_sample_neighbor','gt_without_sample_neighbor','pred_capacity_shortfall',
      'gt_capacity_shortfall','candidate_edges','solve_seconds']
  for method in sorted({r['method'] for r in flat}):
    for tau in config['thresholds']:
      group = [r for r in flat if r['method']==method and r['threshold']==tau]
      data = {'method': method, 'threshold': tau, 'count': len(group)}
      for key in keys:
        values = np.asarray([r[key] for r in group])
        data[key+'_mean'] = float(values.mean())
        data[key+'_median'] = float(np.median(values))
        if key in ('precision','recall','f1','area_ratio'):
          data[key+'_p05'] = float(np.quantile(values,.05))
          data[key+'_p95'] = float(np.quantile(values,.95))
      summary.append(data)
  (out/'summary.json').write_text(json.dumps({'config':config,'summary':summary},indent=2)+'\n')
  with (out/'summary.csv').open('w') as file:
    writer = csv.DictWriter(file, fieldnames=list(summary[0]))
    writer.writeheader()
    writer.writerows(summary)
  for row in summary:
    print(row['method'], row['threshold'], row['count'],
       'P/R/F1=',*[round(row[k+'_mean']*100,2) for k in ('precision','recall','f1')],
       'area=', round(row['area_ratio_mean'],4), flush=True)



def read_manifest(path: Path, data_root: Path, methods: list[str]) -> list[dict]:
  rows = json.loads(path.read_text())
  ids = [row['uid'] for row in rows]
  if not ids or len(ids) != len(set(ids)):
    raise ValueError('Manifest must contain unique, nonempty UIDs')
  for row in rows:
    for key in ['gt', *methods]:
      row[key] = str((data_root / row[key]).resolve())
      if not Path(row[key]).is_file():
        raise FileNotFoundError(row[key])
  return rows


def evaluate(args: argparse.Namespace) -> None:
  rows = read_manifest(args.manifest, args.data_root, args.methods)
  if args.uids:
    selected = set(args.uids.read_text().split())
    rows = [row for row in rows if row['uid'] in selected]
    if len(rows) != len(selected):
      raise ValueError('Requested UIDs absent from manifest')
  if args.limit:
    rows = rows[:args.limit]
  if args.samples < 1 or args.density < 0 or args.max_samples < 0 or args.workers < 1:
    raise ValueError('Invalid sampling/worker parameters')
  if any(tau <= 0 for tau in args.thresholds):
    raise ValueError('Thresholds must be positive')
  config = {
      'inputs_sha256': hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest(),
      'samples': args.samples, 'density': args.density, 'max_samples': args.max_samples,
      'thresholds': args.thresholds, 'methods': args.methods, 'control': not args.no_control,
      'uids': [row['uid'] for row in rows],
      'normalization': 'independent bbox-center / max-radius, existing VAE protocol',
      'mass': 'true triangle area, no mass normalization',
      'solver': 'igraph floating point max flow; all radius neighbors; distance only',
      'quadrature': 'per-face ceil(N*A_i/A) scrambled Halton, uid-hashed seed',
  }
  out = args.out
  out.mkdir(parents=True, exist_ok=True)
  config_path = out / 'config.json'
  if config_path.exists() and json.loads(config_path.read_text()) != config:
    raise ValueError('Output configuration differs; choose a new output directory')
  config_path.write_text(json.dumps(config, indent=2) + '\n')
  record_path = out / 'records.jsonl'
  records = [json.loads(line) for line in record_path.read_text().splitlines()] if record_path.exists() else []
  expected = set(args.methods + ([] if args.no_control else ['gt_control']))
  by_uid = {}
  for record in records:
    by_uid.setdefault(record['uid'], []).append(record['method'])
  if any(len(group) != len(expected) or set(group) != expected for group in by_uid.values()):
    raise ValueError('Partial or duplicate UID in saved results')
  if not set(by_uid).issubset(config['uids']):
    raise ValueError('Saved results include unexpected UIDs')
  tasks = [(row, args.samples, args.density, args.max_samples, args.thresholds,
            args.methods, not args.no_control) for row in rows if row['uid'] not in by_uid]
  print(f'{len(tasks)} UIDs to evaluate; {len(by_uid)} resumed', flush=True)
  started = time.perf_counter()
  with record_path.open('a', buffering=1) as file, ProcessPoolExecutor(max_workers=args.workers) as pool:
    futures = [pool.submit(work, task) for task in tasks]
    for index, future in enumerate(as_completed(futures), 1):
      batch = future.result()
      file.write(''.join(json.dumps(record) + '\n' for record in batch))
      records.extend(batch)
      print(f'{index}/{len(tasks)} UIDs, {time.perf_counter()-started:.1f}s', flush=True)
  summarize(records, out, config)


def self_test(out: Path) -> None:
  """Independent LP cross-check and geometric invariance/locality cases."""
  from scipy.optimize import linprog
  from scipy.sparse import coo_matrix

  out.mkdir(parents=True, exist_ok=True)
  rng = np.random.default_rng(918)
  errors = []
  for n in (3, 5, 10):
    for _ in range(10):
      a, b = rng.uniform(.05, 2, n), rng.uniform(.05, 2, n+2)
      row, col = np.where(rng.random((n, n+2)) < .3)
      size = len(row)
      if not size:
        continue
      matrix = coo_matrix((np.ones(2*size), (np.r_[row, n+col], np.tile(np.arange(size), 2))),
                          shape=(2*n+2, size)).tocsr()
      lp = linprog(-np.ones(size), A_ub=matrix, b_ub=np.r_[a, b], bounds=(0, None), method='highs')
      assert lp.success, lp.message
      error = abs(capacity_score(a, b, row, col)['matched_area'] + lp.fun)
      assert error < 1e-8
      errors.append(error)
  vertices = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=float)
  faces = np.array([[0, 1, 2], [0, 2, 3]])
  square = vertices[faces]
  sub_vertices, sub_faces = trimesh.remesh.subdivide(vertices, faces)
  separated = np.concatenate((square, square + [3, 0, 0]))
  cases = {
      'identity': (square, square, (1, 1)),
      'subdivision': (square, sub_vertices[sub_faces], (1, 1)),
      'diagonal_flip': (square, vertices[[[0, 1, 3], [1, 2, 3]]], (1, 1)),
      'duplicate_all': (square, np.concatenate((square, square)), (.5, 1)),
      'delete_half': (square, square[:1], (1, .5)),
      'duplicate_half': (square, np.concatenate((square, square[:1])), (2/3, 1)),
      'displaced': (square, square + [0, 0, .2], (0, 0)),
      'delete_right_duplicate_left': (separated, np.concatenate((square, square)), (.5, .5)),
      'remote_extra': (separated, np.concatenate((separated, square + [6, 0, 0])), (2/3, 1)),
      'near_duplicate': (separated, np.concatenate((separated, separated + [0, 0, .005])), (.5, 1)),
  }
  results = {}
  for name, (gt, pred, expected) in cases.items():
    gp, gm, _ = sample_triangles(gt, 20000, 42)
    pp, pm, _ = sample_triangles(pred, 20000, 43)
    score = compare_samples(pp, pm, gp, gm, [.02])['0.02']
    assert abs(score['precision']-expected[0]) < .005, (name, score)
    assert abs(score['recall']-expected[1]) < .005, (name, score)
    results[name] = {'expected': expected, 'metrics': score}
    print(name, score['precision'], score['recall'], flush=True)
  results['lp_reference'] = {'cases': len(errors), 'max_error': max(errors)}
  (out / 'self_test.json').write_text(json.dumps(results, indent=2) + '\n')


def report(args: argparse.Namespace) -> None:
  """Present existing results without resampling or redefining the metric."""
  import matplotlib
  matplotlib.use('Agg')
  import matplotlib.pyplot as plt

  records = [json.loads(line) for line in args.records.read_text().splitlines()]
  rows = [row for row in records if row['method'] != 'gt_control']
  methods = list(dict.fromkeys(row['method'] for row in rows))
  # Preserve common benchmark ordering, without making it a requirement for other manifests.
  methods.sort(key=lambda name: (['ours', 'lato', 'meshflow'].index(name)
                                if name in ['ours', 'lato', 'meshflow'] else 3, name))
  uid_sets = [{row['uid'] for row in rows if row['method'] == method} for method in methods]
  assert all(ids == uid_sets[0] for ids in uid_sets), 'Methods have different UID coverage'
  out = args.out
  out.mkdir(parents=True, exist_ok=True)
  tau = str(args.threshold)
  labels = {'ours': 'Ours', 'lato': 'LATO', 'meshflow': 'MeshFlow'}
  summary = []
  for method in methods:
    group = [row['metrics'][tau] for row in rows if row['method'] == method]
    ratio = np.array([row['area_ratio'] for row in group])
    p = np.array([row['precision'] for row in group])
    r = np.array([row['recall'] for row in group])
    f1 = np.array([row['f1'] for row in group])
    summary.append({
        'method': method, 'n': len(group), 'precision_pct': float(100*p.mean()),
        'recall_pct': float(100*r.mean()), 'f1_pct': float(100*f1.mean()),
        'unmatched_pred_pct': float(100*(1-p).mean()),
        'unmatched_gt_pct': float(100*(1-r).mean()),
        'area_ratio_mean': float(ratio.mean()), 'area_ratio_median': float(np.median(ratio)),
        'area_ratio_p95': float(np.quantile(ratio, .95)),
        'area_excess_pct': float(100*np.maximum(ratio-1, 0).mean()),
        'area_deficit_pct': float(100*np.maximum(1-ratio, 0).mean()),
    })
  (out / 'presentation_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
  with (out / 'presentation_summary.csv').open('w') as file:
    writer = csv.DictWriter(file, fieldnames=list(summary[0]))
    writer.writeheader()
    writer.writerows(summary)
  plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
  colors = ['#2878B5', '#D9822B', '#4E9564']
  fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.8), layout='constrained')
  y = np.arange(len(methods))
  mean = np.array([row['area_ratio_mean'] for row in summary])*100
  median = np.array([row['area_ratio_median'] for row in summary])*100
  axes[0].barh(y, mean, color=[colors[i % 3] for i in y], height=.55)
  axes[0].scatter(median, y, marker='D', s=28, color='#222222', label='Median', zorder=3)
  axes[0].axvline(100, color='#555555', ls='--', lw=1, label='GT = 100')
  for i, value in enumerate(mean):
    axes[0].text(value+2, i, f'{value:.1f}', va='center')
  axes[0].set(yticks=y, yticklabels=[labels.get(m, m) for m in methods],
              xlabel='Predicted triangle area (GT = 100 for each mesh)',
              title='How much surface area is generated?', xlim=(0, max(mean)*1.23))
  axes[0].invert_yaxis()
  axes[0].legend(frameon=False, loc='lower right', fontsize=8)
  pred = np.array([row['unmatched_pred_pct'] for row in summary])
  gt = np.array([row['unmatched_gt_pct'] for row in summary])
  axes[1].barh(y-.17, pred, height=.3, color='#C37743', label='Unmatched prediction / predicted area')
  axes[1].barh(y+.17, gt, height=.3, color='#5495BD', label='Unmatched GT / GT area')
  for i in y:
    axes[1].text(pred[i]+.3, i-.17, f'{pred[i]:.2f}%', va='center', fontsize=9)
    axes[1].text(gt[i]+.3, i+.17, f'{gt[i]:.2f}%', va='center', fontsize=9)
  axes[1].set(yticks=y, yticklabels=[labels.get(m, m) for m in methods],
              xlabel='Unmatched area (%)', title=f'Local matching at tolerance {args.threshold}',
              xlim=(0, max(pred.max(), gt.max())*1.3))
  axes[1].invert_yaxis()
  axes[1].legend(frameon=False, loc='lower right', fontsize=7)
  fig.suptitle(f'VAE reconstruction: {len(uid_sets[0]):,} common shapes; equal weight per shape')
  fig.savefig(out / 'surface_area_summary.pdf')
  fig.savefig(out / 'surface_area_summary.png', dpi=180)
  plt.close(fig)
  lines = ['# Area-Capacitated Surface Matching Summary', '',
           '| Method | Area Ratio Mean | Area Ratio Median | Unmatched Pred Area (%) | Unmatched GT Area (%) |',
           '|---|---:|---:|---:|---:|']
  for row in summary:
    lines.append(f"| {labels.get(row['method'], row['method'])} | {row['area_ratio_mean']:.4f} | "
                 f"{row['area_ratio_median']:.4f} | {row['unmatched_pred_pct']:.2f} | "
                 f"{row['unmatched_gt_pct']:.2f} |")
  (out / 'SUMMARY.md').write_text('\n'.join(lines) + '\n')
  print('\n'.join(lines), flush=True)


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  sub = parser.add_subparsers(dest='command', required=True)
  evaluate_parser = sub.add_parser('evaluate', help='Evaluate meshes listed in a JSON manifest')
  evaluate_parser.add_argument('--manifest', type=Path, required=True)
  evaluate_parser.add_argument('--data-root', type=Path, default=Path('.'),
                               help='Base for relative mesh paths; normally the repository root')
  evaluate_parser.add_argument('--samples', type=int, default=20000)
  evaluate_parser.add_argument('--density', type=float, default=8000)
  evaluate_parser.add_argument('--max-samples', type=int, default=200000)
  evaluate_parser.add_argument('--thresholds', type=float, nargs='+', default=[.02])
  evaluate_parser.add_argument('--methods', nargs='+', default=['ours', 'lato', 'meshflow'])
  evaluate_parser.add_argument('--workers', type=int, default=6)
  evaluate_parser.add_argument('--limit', type=int)
  evaluate_parser.add_argument('--uids', type=Path)
  evaluate_parser.add_argument('--no-control', action='store_true')
  evaluate_parser.add_argument('--out', type=Path, required=True)
  test_parser = sub.add_parser('self-test', help='Check duplication, deletion, re-tessellation and max flow')
  test_parser.add_argument('--out', type=Path, required=True)
  report_parser = sub.add_parser('report', help='Make tables and figures from saved results')
  report_parser.add_argument('--records', type=Path, required=True)
  report_parser.add_argument('--threshold', type=float, default=.02)
  report_parser.add_argument('--out', type=Path, required=True)
  args = parser.parse_args()
  if args.command == 'evaluate':
    evaluate(args)
  elif args.command == 'self-test':
    self_test(args.out)
  else:
    report(args)


if __name__ == '__main__':
  main()
