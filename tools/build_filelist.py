import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import os
import pickle
from pathlib import Path
import sys
from typing import Iterable
import numpy as np
import torch
from ocnn.octree import xyz2key
from tqdm import tqdm
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
  sys.path.append(str(REPO_ROOT))
from octbvh.utils import mesh_utils


def parse_args():
  parser = argparse.ArgumentParser(
      description="Build per-dataset Objaverse filelists from metadata and mesh dumps."
  )
  parser.add_argument(
      "--root",
      type=Path,
      default=Path("data/Objaverse"),
      help="Objaverse root directory.",
  )
  parser.add_argument(
      "--out-dir",
      type=Path,
      default=None,
      help="Directory to save generated filelists. Defaults to <root>/filelist.",
  )
  parser.add_argument(
      "--rejected-out-dir",
      type=Path,
      default=None,
      help=(
          "Optional directory for per-filter rejected filelists. Each status is "
          "written to <dir>/<status>/<dataset>.txt."
      ),
  )
  parser.add_argument(
      "--min-faces",
      type=int,
      default=100,
      help="Keep meshes whose face count is at least this threshold.",
  )
  parser.add_argument(
      "--max-faces",
      type=int,
      default=20000,
      help="Keep meshes whose face count is at most this threshold.",
  )
  parser.add_argument(
      "--max-degenerate-face-loss",
      type=float,
      default=0.05,
      help="Maximum fraction of faces removed as degenerate during mandatory cleanup.",
  )
  parser.add_argument(
      "--max-overflow-ratio",
      type=float,
      default=0.05,
      help="Maximum fraction of processed triangles beyond one triangle per occupied finest leaf.",
  )
  parser.add_argument(
      "--max-collision-area-ratio",
      type=float,
      default=0.05,
      help="Maximum surface-area fraction covered by triangles in multi-triangle finest leaves.",
  )
  parser.add_argument(
      "--triangle-quality-threshold",
      type=float,
      default=0.04,
      help="Triangle quality threshold below which a face is considered skinny.",
  )
  parser.add_argument(
      "--max-skinny-face-ratio",
      type=float,
      default=0.03,
      help="Maximum fraction of faces whose quality is below the skinny threshold.",
  )
  parser.add_argument(
      "--max-skinny-area-ratio",
      type=float,
      default=0.02,
      help="Maximum area fraction contributed by skinny faces.",
  )
  parser.add_argument(
      "--max-vertex-face-ratio",
      type=float,
      default=1.0,
      help=(
          "Maximum vertex/face ratio after cleanup. Welded manifolds stay near 0.5 "
          "while triangle soups approach 3.0."
      ),
  )
  parser.add_argument(
      "--max-nonmanifold-edge-ratio",
      type=float,
      default=0.05,
      help="Maximum fraction of undirected edges incident to more than two faces.",
  )
  parser.add_argument(
      "--depth",
      type=int,
      default=9,
      help="OctBVH depth used for processed mesh quantization and leaf occupancy filtering.",
  )
  parser.add_argument(
      "--quantize-method",
      choices=("none", "floor", "mean"),
      default="none",
      help="Global mesh vertex quantization used by processed mesh loading.",
  )
  parser.add_argument(
      "--mesh-rotation",
      type=float,
      nargs=3,
      default=(0.0, 0.0, 0.0),
      metavar=("RX", "RY", "RZ"),
      help="Euler rotation in degrees applied before preprocessing mesh dumps.",
  )
  parser.add_argument(
      "--mesh-normalization",
      choices=("unit_sphere", "unit_cube"),
      default="unit_cube",
      help="Mesh normalization used before OctBVH leaf assignment.",
  )
  parser.add_argument(
      "--datasets",
      nargs="*",
      default=None,
      help="Optional dataset names to process. Defaults to every dataset with metadata.csv.",
  )
  parser.add_argument(
      "--limit",
      type=int,
      default=None,
      help="Optional maximum number of metadata rows to process per dataset.",
  )
  parser.add_argument(
      "--workers",
      type=int,
      default=min(8, os.cpu_count() or 1),
      help="Number of workers used to load mesh_dumps in parallel.",
  )
  parser.add_argument(
      "--report-dir",
      type=Path,
      default=None,
      help="Optional directory for per-dataset CSV reports containing all metrics.",
  )
  return parser.parse_args()


def count_faces(data) -> int:
  if isinstance(data, dict):
    if "faces" in data and data["faces"] is not None:
      vertices = data.get("vertices")
      if vertices is not None and np.asarray(vertices).size == 0:
        return 0
      return len(data["faces"])
    if "objects" in data and data["objects"] is not None:
      return sum(count_faces(item) for item in data["objects"])
    return 0

  if isinstance(data, (list, tuple)):
    return sum(count_faces(item) for item in data)

  return 0


def load_face_count(pickle_path: Path) -> int:
  with pickle_path.open("rb") as f:
    mesh_dump = pickle.load(f)
  return count_faces(mesh_dump)


def classify_face_count(face_count: int, min_faces: int, max_faces: int) -> str | None:
  if face_count < min_faces:
    return "skipped_by_min_faces"
  if face_count > max_faces:
    return "skipped_by_max_faces"
  return None


def _leaf_keys_from_centroids(tri_centers: torch.Tensor, depth: int) -> torch.Tensor:
  """Match the centroid-to-leaf quantization used by ``Octree.build_octree``."""
  scale = 2 ** (depth - 1)
  coords = torch.floor((tri_centers + 1.0) * scale)
  coords = coords.clamp_min(0).long()
  return xyz2key(coords[:, 0], coords[:, 1], coords[:, 2], None, depth=depth)


def representability_metrics(
    mesh,
    depth: int,
    cleanup_stats: dict[str, int],
    triangle_quality_threshold: float) -> dict[str, float | int]:
  vertices = torch.from_numpy(np.asarray(mesh.vertices)).float()
  faces = torch.from_numpy(np.asarray(mesh.faces)).long()
  if vertices.ndim != 2 or vertices.shape[1] != 3 or vertices.shape[0] == 0:
    raise ValueError("Mesh vertices must have shape (V, 3) and be non-empty.")
  if faces.ndim != 2 or faces.shape[1] != 3 or faces.shape[0] == 0:
    raise ValueError("Mesh faces must have shape (F, 3) and be non-empty.")
  if not torch.isfinite(vertices).all():
    raise ValueError("Mesh vertices contain non-finite values.")
  if faces.min() < 0 or faces.max() >= vertices.shape[0]:
    raise ValueError("Mesh faces contain invalid vertex indices.")

  triangles = vertices[faces]
  tri_centers = triangles.mean(dim=1)
  keys = _leaf_keys_from_centroids(tri_centers, depth)
  _, face_to_node, counts = torch.unique(
      keys, sorted=True, return_inverse=True, return_counts=True)

  cross = torch.cross(
      triangles[:, 1] - triangles[:, 0],
      triangles[:, 2] - triangles[:, 0],
      dim=1)
  areas = torch.linalg.vector_norm(cross, dim=1) * 0.5
  edge_lengths = torch.stack((
      torch.linalg.vector_norm(triangles[:, 1] - triangles[:, 0], dim=1),
      torch.linalg.vector_norm(triangles[:, 2] - triangles[:, 1], dim=1),
      torch.linalg.vector_norm(triangles[:, 0] - triangles[:, 2], dim=1)), dim=1)
  quality_denom = edge_lengths.square().sum(dim=1).clamp_min(torch.finfo(areas.dtype).tiny)
  triangle_quality = 4.0 * np.sqrt(3.0) * areas / quality_denom
  skinny_face_mask = triangle_quality < triangle_quality_threshold

  edges = torch.cat((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]), dim=0)
  canonical_edges = torch.sort(edges, dim=1).values
  _, edge_counts = torch.unique(canonical_edges, dim=0, return_counts=True)

  colliding_face_mask = counts[face_to_node] > 1
  total_area = areas.sum().clamp_min(torch.finfo(areas.dtype).tiny)

  processed_face_count = int(faces.shape[0])
  occupied_leaf_count = int(counts.shape[0])
  raw_face_count = cleanup_stats["raw_face_count"]
  return {
      "cleanup_face_loss": float(
          (raw_face_count - cleanup_stats["cleaned_face_count"]) / max(raw_face_count, 1)),
      "degenerate_face_loss": float(
          cleanup_stats["degenerate_face_count"] / max(raw_face_count, 1)),
      "duplicate_face_loss": float(
          cleanup_stats["duplicate_face_count"] / max(raw_face_count, 1)),
      "overflow_ratio": float(
          (processed_face_count - occupied_leaf_count) / processed_face_count),
      "collision_face_ratio": float(colliding_face_mask.float().mean().item()),
      "collision_area_ratio": float(
          (areas[colliding_face_mask].sum() / total_area).item()),
      "max_leaf_occupancy": int(counts.max().item()),
      "vertex_face_ratio": float(vertices.shape[0] / processed_face_count),
      "min_triangle_quality": float(triangle_quality.min().item()),
      "p01_triangle_quality": float(torch.quantile(triangle_quality, 0.01).item()),
      "skinny_face_ratio": float(skinny_face_mask.float().mean().item()),
      "skinny_area_ratio": float(
          (areas[skinny_face_mask].sum() / total_area).item()),
      "nonmanifold_edge_ratio": float((edge_counts > 2).float().mean().item()),
      "boundary_edge_ratio": float((edge_counts == 1).float().mean().item()),
  }


def analyze_mesh_for_sha(item) -> dict:
  (sha256, pickle_path, min_faces, max_faces, max_degenerate_face_loss,
   max_overflow_ratio,
   max_collision_area_ratio, triangle_quality_threshold,
   max_skinny_face_ratio, max_skinny_area_ratio, max_vertex_face_ratio,
   max_nonmanifold_edge_ratio, depth,
   quantize_method, mesh_rotation, mesh_normalization) = item
  raw_face_count = load_face_count(pickle_path)
  if raw_face_count < min_faces:
    return {"sha256": sha256, "status": "skipped_by_min_faces"}

  try:
    mesh, cleanup_stats = mesh_utils.load_processed_mesh(
        str(pickle_path), depth=depth, quantize_method=quantize_method,
        mesh_rotation=mesh_rotation, mesh_normalization=mesh_normalization,
        return_cleanup_stats=True)
    processed_face_count = int(mesh.faces.shape[0])
    status = classify_face_count(processed_face_count, min_faces, max_faces)
    if status is not None:
      return {"sha256": sha256, "status": status}
    metrics = representability_metrics(
        mesh, depth, cleanup_stats, triangle_quality_threshold)
  except (ValueError, IndexError) as exc:
    return {"sha256": sha256, "status": "processed_invalid", "error": str(exc)}

  if metrics["degenerate_face_loss"] > max_degenerate_face_loss:
    return {
        "sha256": sha256,
        "status": "skipped_by_degenerate_face_loss",
        **metrics,
    }
  if metrics["overflow_ratio"] > max_overflow_ratio:
    return {
        "sha256": sha256,
        "status": "skipped_by_overflow_ratio",
        **metrics,
    }
  if metrics["collision_area_ratio"] > max_collision_area_ratio:
    return {
        "sha256": sha256,
        "status": "skipped_by_collision_area_ratio",
        **metrics,
    }
  if (max_skinny_face_ratio is not None
      and metrics["skinny_face_ratio"] > max_skinny_face_ratio):
    return {
        "sha256": sha256,
        "status": "skipped_by_skinny_face_ratio",
        **metrics,
    }
  if (max_skinny_area_ratio is not None
      and metrics["skinny_area_ratio"] > max_skinny_area_ratio):
    return {
        "sha256": sha256,
        "status": "skipped_by_skinny_area_ratio",
        **metrics,
    }
  if (max_vertex_face_ratio is not None
      and metrics["vertex_face_ratio"] > max_vertex_face_ratio):
    return {
        "sha256": sha256,
        "status": "skipped_by_vertex_face_ratio",
        **metrics,
    }
  if (max_nonmanifold_edge_ratio is not None
      and metrics["nonmanifold_edge_ratio"] > max_nonmanifold_edge_ratio):
    return {
        "sha256": sha256,
        "status": "skipped_by_nonmanifold_edge_ratio",
        **metrics,
    }

  return {"sha256": sha256, "status": "kept", **metrics}


def iter_datasets(root: Path, names: list[str] | None) -> Iterable[Path]:
  if names:
    for name in names:
      dataset_dir = root / name
      if not dataset_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {dataset_dir}")
      yield dataset_dir
    return

  for dataset_dir in sorted(root.iterdir()):
    if not dataset_dir.is_dir():
      continue
    if (dataset_dir / "metadata.csv").is_file():
      yield dataset_dir


def write_metrics_report(
    report_dir: Path | None,
    dataset_name: str,
    results: list[dict]) -> None:
  if report_dir is None:
    return

  report_dir.mkdir(parents=True, exist_ok=True)
  report_path = report_dir / f"{dataset_name}.csv"
  fieldnames = sorted({key for result in results for key in result})
  with report_path.open("w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(results)


def build_filelist(
    dataset_dir: Path,
    out_dir: Path,
    min_faces: int,
    max_faces: int,
    max_degenerate_face_loss: float,
    max_overflow_ratio: float,
    max_collision_area_ratio: float,
    triangle_quality_threshold: float,
    max_skinny_face_ratio: float | None,
    max_skinny_area_ratio: float | None,
    max_vertex_face_ratio: float | None,
    max_nonmanifold_edge_ratio: float | None,
    depth: int,
    quantize_method: str,
    mesh_rotation: tuple[float, float, float],
    mesh_normalization: str,
    rejected_out_dir: Path | None = None,
    report_dir: Path | None = None,
    limit: int | None = None,
    workers: int = 1,
):
  dataset_name = dataset_dir.name
  metadata_path = dataset_dir / "metadata.csv"
  mesh_dump_dir = dataset_dir / "mesh_dumps"
  out_path = out_dir / f"{dataset_name}.txt"

  stats = {
      "metadata_rows": 0,
      "duplicate_sha": 0,
      "missing_pickle": 0,
      "kept": 0,
      "skipped_by_min_faces": 0,
      "skipped_by_max_faces": 0,
      "processed_invalid": 0,
      "skipped_by_degenerate_face_loss": 0,
      "skipped_by_overflow_ratio": 0,
      "skipped_by_collision_area_ratio": 0,
      "skipped_by_skinny_face_ratio": 0,
      "skipped_by_skinny_area_ratio": 0,
      "skipped_by_vertex_face_ratio": 0,
      "skipped_by_nonmanifold_edge_ratio": 0,
  }
  seen_sha = set()
  kept_sha256 = []
  rejected_sha256: dict[str, list[str]] = {}
  candidates = []
  results = []

  if not metadata_path.is_file():
    raise FileNotFoundError(f"Metadata file does not exist: {metadata_path}")

  first_pickle = None
  if mesh_dump_dir.is_dir():
    first_pickle = next(mesh_dump_dir.glob("*.pickle"), None)

  if first_pickle is None:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path.write_text("", encoding="utf-8")
    print(f"[{dataset_name}] mesh_dumps empty, wrote empty filelist: {out_path}")
    return

  with metadata_path.open("r", encoding="utf-8", newline="") as f:
    reader = csv.DictReader(f)
    if reader.fieldnames is None or "sha256" not in reader.fieldnames:
      raise ValueError(f"`sha256` column not found in {metadata_path}")

    for row in reader:
      if limit is not None and stats["metadata_rows"] >= limit:
        break

      stats["metadata_rows"] += 1

      sha256 = row.get("sha256", "").strip()

      if sha256 in seen_sha:
        stats["duplicate_sha"] += 1
        continue
      seen_sha.add(sha256)

      pickle_path = mesh_dump_dir / f"{sha256}.pickle"
      if not pickle_path.is_file():
        stats["missing_pickle"] += 1
        continue

      candidates.append((
          sha256, pickle_path, min_faces, max_faces, max_degenerate_face_loss,
          max_overflow_ratio,
          max_collision_area_ratio, triangle_quality_threshold,
          max_skinny_face_ratio, max_skinny_area_ratio,
          max_vertex_face_ratio,
          max_nonmanifold_edge_ratio, depth, quantize_method, mesh_rotation,
          mesh_normalization))

  if workers <= 1:
    iterator = map(analyze_mesh_for_sha, candidates)
    for result in tqdm(iterator, total=len(candidates), desc=f"{dataset_name} meshes", unit="mesh"):
      results.append(result)
      status = result["status"]
      if status == "kept":
        kept_sha256.append(f"{dataset_name}/{result['sha256']}")
      else:
        rejected_sha256.setdefault(status, []).append(
            f"{dataset_name}/{result['sha256']}")
      stats[status] += 1
  else:
    with ProcessPoolExecutor(max_workers=workers) as executor:
      iterator = executor.map(analyze_mesh_for_sha, candidates, chunksize=64)
      for result in tqdm(iterator, total=len(candidates), desc=f"{dataset_name} meshes", unit="mesh"):
        results.append(result)
        status = result["status"]
        if status == "kept":
          kept_sha256.append(f"{dataset_name}/{result['sha256']}")
        else:
          rejected_sha256.setdefault(status, []).append(
              f"{dataset_name}/{result['sha256']}")
        stats[status] += 1

  out_dir.mkdir(parents=True, exist_ok=True)
  with out_path.open("w", encoding="utf-8") as f:
    for sha256 in kept_sha256:
      f.write(f"{sha256}\n")

  if rejected_out_dir is not None:
    for status, tokens in rejected_sha256.items():
      status_dir = rejected_out_dir / status
      status_dir.mkdir(parents=True, exist_ok=True)
      rejected_path = status_dir / f"{dataset_name}.txt"
      with rejected_path.open("w", encoding="utf-8") as f:
        for token in tokens:
            f.write(f"{token}\n")

  write_metrics_report(report_dir, dataset_name, results)

  print(
      f"[{dataset_name}] kept {stats['kept']} / {stats['metadata_rows']} "
      f"(missing_pickle={stats['missing_pickle']}, "
      f"duplicate_sha={stats['duplicate_sha']}, "
      f"skipped_by_min_faces={stats['skipped_by_min_faces']}, "
      f"skipped_by_max_faces={stats['skipped_by_max_faces']}, "
      f"processed_invalid={stats['processed_invalid']}, "
      f"skipped_by_degenerate_face_loss={stats['skipped_by_degenerate_face_loss']}, "
      f"skipped_by_overflow_ratio={stats['skipped_by_overflow_ratio']}, "
      f"skipped_by_collision_area_ratio={stats['skipped_by_collision_area_ratio']}, "
      f"skipped_by_skinny_face_ratio={stats['skipped_by_skinny_face_ratio']}, "
      f"skipped_by_skinny_area_ratio={stats['skipped_by_skinny_area_ratio']}, "
      f"skipped_by_vertex_face_ratio={stats['skipped_by_vertex_face_ratio']}, "
      f"skipped_by_nonmanifold_edge_ratio={stats['skipped_by_nonmanifold_edge_ratio']}) "
      f"-> {out_path}"
  )


def main():
  args = parse_args()
  if args.min_faces < 0:
    raise ValueError("--min-faces must be non-negative.")
  if args.max_faces < args.min_faces:
    raise ValueError("--max-faces must be greater than or equal to --min-faces.")
  for name in (
      "max_degenerate_face_loss", "max_overflow_ratio",
      "max_collision_area_ratio", "triangle_quality_threshold"):
    value = getattr(args, name)
    if not 0.0 <= value <= 1.0:
      raise ValueError(f"--{name.replace('_', '-')} must be in [0, 1].")
  for name in (
      "max_skinny_face_ratio", "max_skinny_area_ratio",
      "max_nonmanifold_edge_ratio"):
    value = getattr(args, name)
    if value is not None and not 0.0 <= value <= 1.0:
      raise ValueError(f"--{name.replace('_', '-')} must be in [0, 1].")
  if args.max_vertex_face_ratio is not None and args.max_vertex_face_ratio <= 0.0:
    raise ValueError("--max-vertex-face-ratio must be positive.")

  root = args.root
  out_dir = args.out_dir or (root / "filelist")
  out_dir.mkdir(parents=True, exist_ok=True)
  mesh_rotation = tuple(args.mesh_rotation)
  dataset_dirs = list(iter_datasets(root, args.datasets))

  for dataset_dir in tqdm(dataset_dirs, desc="datasets", unit="dataset"):
    tqdm.write(f"Processing dataset: {dataset_dir.name}")
    build_filelist(
        dataset_dir, out_dir, args.min_faces, args.max_faces,
        args.max_degenerate_face_loss, args.max_overflow_ratio,
        args.max_collision_area_ratio,
        args.triangle_quality_threshold, args.max_skinny_face_ratio,
        args.max_skinny_area_ratio, args.max_vertex_face_ratio,
        args.max_nonmanifold_edge_ratio,
        args.depth, args.quantize_method, mesh_rotation,
        args.mesh_normalization, args.rejected_out_dir, args.report_dir,
        args.limit, args.workers)


if __name__ == "__main__":
  main()
