"""Run TRELLIS2 point-cloud-conditioned SS/SLat/OctBVH inference.

Modes:
  ss_voxel   : point cloud -> SS Flow + SS VAE decoder -> voxel PLY
  slat_bvhvae: point cloud + disk shape-latent coords -> SLat Flow -> mesh
  full       : point cloud -> SS Flow -> SLat Flow -> OctBVH/OctEdge mesh
"""

import argparse
import csv
import math
import os
import sys
from contextlib import nullcontext
from pathlib import Path

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pandas as pd
import torch
import utils3d
from tqdm import tqdm

from trellis2.pipelines import Trellis2PointToOctMeshPipeline


DEFAULT_STEPS = 25
DEFAULT_SS_CFG_STRENGTH = 1.5
DEFAULT_SLAT_CFG_STRENGTH = 3.0


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(
    description='Run point-cloud-conditioned OctMesh inference.',
  )
  parser.add_argument('--run-mode', choices=['ss_voxel', 'slat_bvhvae', 'full'], default='full')
  parser.add_argument('--data-root', default='data/Objaverse')
  parser.add_argument('--subset', action='append', required=True)
  parser.add_argument('--point-cloud-name', default='hunyuan3d_omni_40960')
  parser.add_argument('--shape-latent-name', default='octbvh')
  parser.add_argument('--filelist', default=None)
  parser.add_argument('--limit', type=int, default=None)

  parser.add_argument(
    '--ss-flow-config',
    default='configs/trellis2/gen/ss_flow_point_dit_1_3B_64_bf16.json',
  )
  parser.add_argument('--ss-flow-ckpt', default='checkpoints/point_to_mesh/ss_flow.pt')
  parser.add_argument('--ss-vae-config', default='configs/trellis2/scvae/ss_vae_conv3d_16l8_fp16.json')
  parser.add_argument('--ss-vae-decoder-ckpt', default='checkpoints/ss_vae/ss_vae_decoder.pt')
  parser.add_argument(
    '--ss-logit-threshold',
    type=float,
    default=0.0,
    help='Raw-logit threshold used by the sparse-structure VAE decoder.',
  )
  parser.add_argument(
    '--slat-flow-config',
    default='configs/trellis2/gen/slat_flow_point2octbvh_bf16.json',
  )
  parser.add_argument('--slat-flow-ckpt', default='checkpoints/point_to_mesh/slat_flow.pt')
  parser.add_argument(
    '--point-encoder-ckpt',
    default=None,
    help='Fallback point-encoder checkpoint used by every enabled Flow stage.',
  )
  parser.add_argument(
    '--ss-point-encoder-ckpt',
    default='checkpoints/point_to_mesh/ss_point_encoder.pt',
    help='Point encoder checkpoint paired with --ss-flow-ckpt.',
  )
  parser.add_argument(
    '--slat-point-encoder-ckpt',
    default='checkpoints/point_to_mesh/slat_point_encoder.pt',
    help='Point encoder checkpoint paired with --slat-flow-ckpt.',
  )

  parser.add_argument('--octbvh-config', default='configs/bvhvae.yaml')
  parser.add_argument('--octbvh-logdir', default=None)
  parser.add_argument('--octbvh-ckpt', default='checkpoints/octbvh_vae/octbvh_vae.pth')
  parser.add_argument('--octedge-config', default='configs/octedge_bvh.yaml')
  parser.add_argument('--octedge-ckpt', default='checkpoints/edgematch/edgematch.pth')

  parser.add_argument('--steps', type=int, default=DEFAULT_STEPS)
  parser.add_argument('--cfg-strength', type=float, default=DEFAULT_SLAT_CFG_STRENGTH)
  parser.add_argument('--ss-cfg-strength', type=float, default=DEFAULT_SS_CFG_STRENGTH)
  parser.add_argument('--slat-cfg-strength', type=float, default=DEFAULT_SLAT_CFG_STRENGTH)
  parser.add_argument('--cfg-interval', type=float, nargs=2, default=(0.0, 1.0))
  parser.add_argument('--rescale-t', type=float, default=1.0)
  parser.add_argument('--num-faces', type=int, default=None,
                      help='Target face count. Required by flows trained with a face count condition.')
  parser.add_argument('--num-faces-scale', type=float, default=None,
                      help='Per-sample target face count = round(scale * GT num_faces from asset_stats).')
  parser.add_argument('--face-count-stage', choices=['both', 'ss'], default='both',
                      help='Use ss for a face-conditioned SS Flow paired with an unconditioned SLat Flow.')
  parser.add_argument('--ss-face-cfg-strength', type=float, default=None,
                      help='Separate SS face CFG; unset keeps joint CFG, equal to SS CFG gives the same result.')
  parser.add_argument('--ss-face-modulation-scale', type=float, default=1.0,
                      help='Scale the independent SS face modulation relative to its learned null (not CFG).')
  parser.add_argument('--slat-face-modulation-scale', type=float, default=1.0,
                      help='Same knob on SLat Flow; requires --face-count-stage both.')
  parser.add_argument('--seed', type=int, default=42)
  parser.add_argument('--output-dir', default='outputs/point_to_octmesh')
  parser.add_argument('--overwrite', action='store_true')
  parser.add_argument('--export-point-cloud', action='store_true')
  parser.add_argument('--device', default='auto')
  parser.add_argument('--amp-dtype', choices=['none', 'float16', 'bfloat16'], default='bfloat16')
  return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
  if args.limit is not None and args.limit <= 0:
    raise ValueError('--limit must be positive')
  if args.num_faces is not None and args.num_faces_scale is not None:
    raise ValueError('--num-faces and --num-faces-scale are mutually exclusive')
  if args.num_faces is not None and args.num_faces <= 0:
    raise ValueError('--num-faces must be positive')
  if args.num_faces_scale is not None and (not math.isfinite(args.num_faces_scale) or args.num_faces_scale <= 0):
    raise ValueError('--num-faces-scale must be finite and positive')
  has_ss_face_controls = args.ss_face_cfg_strength is not None or args.ss_face_modulation_scale != 1.0
  if args.run_mode == 'slat_bvhvae' and (args.face_count_stage == 'ss' or has_ss_face_controls):
    raise ValueError('SS face controls require ss_voxel or full mode')
  if (has_ss_face_controls or args.face_count_stage == 'ss') and args.num_faces is None and args.num_faces_scale is None:
    raise ValueError('SS face controls require --num-faces or --num-faces-scale')
  if args.slat_face_modulation_scale != 1.0:
    if args.run_mode == 'ss_voxel':
      raise ValueError('SLat face controls require slat_bvhvae or full mode')
    if args.face_count_stage != 'both':
      raise ValueError('--slat-face-modulation-scale requires --face-count-stage both')
    if args.num_faces is None and args.num_faces_scale is None:
      raise ValueError('SLat face controls require --num-faces or --num-faces-scale')
  if args.run_mode in ['ss_voxel', 'full']:
    if args.ss_flow_ckpt is None or args.ss_vae_decoder_ckpt is None:
      raise ValueError('--ss-flow-ckpt and --ss-vae-decoder-ckpt are required')
  if args.run_mode in ['slat_bvhvae', 'full'] and args.slat_flow_ckpt is None:
    raise ValueError('--slat-flow-ckpt is required for slat_bvhvae/full')
  if args.run_mode != 'ss_voxel' and args.octbvh_ckpt is None:
    raise ValueError('--octbvh-ckpt is required for slat_bvhvae/full')
  if args.run_mode != 'ss_voxel' and args.octbvh_config is None and args.octbvh_logdir is None:
    raise ValueError('--octbvh-config or --octbvh-logdir is required for slat_bvhvae/full')


def uids_from_filelist(filelist: str, subset: str, limit: int | None) -> list[str]:
  uids = []
  with open(filelist, 'r') as f:
    for line in f:
      token = line.strip()
      if not token:
        continue
      token_subset, separator, uid = token.partition('/')
      if not separator or token_subset == subset:
        uids.append(uid if separator else token_subset)
      if limit is not None and len(uids) >= limit:
        break
  return uids


def discover_uids(data_root: Path, subset: str, args: argparse.Namespace) -> list[str]:
  if args.filelist is not None:
    return uids_from_filelist(args.filelist, subset, args.limit)
  point_cloud_dir = data_root / subset / 'point_clouds' / args.point_cloud_name
  if not point_cloud_dir.is_dir():
    raise FileNotFoundError(f'Point-cloud directory not found: {point_cloud_dir}')
  uids = sorted(path.stem for path in point_cloud_dir.glob('*.npz'))
  return uids if args.limit is None else uids[:args.limit]


def load_gt_face_counts(data_root: Path, subset: str) -> dict[str, int]:
  """Raw mesh-dump face counts written by ``data_toolkit/count_faces.py``."""
  table = pd.read_csv(data_root / subset / 'asset_stats' / 'metadata.csv', usecols=['sha256', 'num_faces'])
  return dict(zip(table['sha256'], table['num_faces'].astype(int)))


def load_point_cloud(path: Path) -> torch.Tensor:
  with np.load(path) as data:
    points = torch.from_numpy(data['points']).float()
    normals = torch.from_numpy(data['normals']).float()
  sharpedge_labels = torch.zeros(points.shape[0], 1)
  return torch.cat([points, normals, sharpedge_labels], dim=-1).unsqueeze(0)


def load_coords(path: Path) -> torch.Tensor:
  with np.load(path) as data:
    return torch.from_numpy(data['coords']).int()


def save_points(points: torch.Tensor, output_path: Path) -> None:
  output_path.parent.mkdir(parents=True, exist_ok=True)
  utils3d.io.write_ply(str(output_path), points.detach().cpu().numpy())


def save_voxels(coords: torch.Tensor, output_path: Path, resolution: int) -> int:
  points = ((coords.detach().cpu().float() + 0.5) / resolution - 0.5).numpy()
  output_path.parent.mkdir(parents=True, exist_ok=True)
  utils3d.io.write_ply(str(output_path), points)
  return len(points)


def inference_context(args: argparse.Namespace, device_type: str):
  if args.amp_dtype == 'none' or device_type != 'cuda':
    return nullcontext()
  dtype = {'float16': torch.float16, 'bfloat16': torch.bfloat16}[args.amp_dtype]
  return torch.autocast(device_type='cuda', dtype=dtype)


def sampler_params(default_strength: float, stage_strength: float | None) -> dict:
  return {'guidance_strength': default_strength if stage_strength is None else stage_strength}


def build_pipeline(args: argparse.Namespace, device: str) -> Trellis2PointToOctMeshPipeline:
  use_ss_flow = args.run_mode in ['ss_voxel', 'full']
  use_slat_flow = args.run_mode in ['slat_bvhvae', 'full']
  return Trellis2PointToOctMeshPipeline.from_components(
    octbvh_config=args.octbvh_config if args.octbvh_logdir is None else None,
    octbvh_logdir=args.octbvh_logdir,
    octbvh_ckpt=args.octbvh_ckpt,
    octedge_config=args.octedge_config,
    octedge_ckpt=args.octedge_ckpt,
    slat_flow_config=args.slat_flow_config if use_slat_flow else None,
    slat_flow_ckpt=args.slat_flow_ckpt if use_slat_flow else None,
    ss_flow_config=args.ss_flow_config if use_ss_flow else None,
    ss_flow_ckpt=args.ss_flow_ckpt if use_ss_flow else None,
    ss_vae_config=args.ss_vae_config if use_ss_flow else None,
    ss_vae_decoder_ckpt=args.ss_vae_decoder_ckpt if use_ss_flow else None,
    point_encoder_checkpoint=args.point_encoder_ckpt,
    ss_point_encoder_checkpoint=args.ss_point_encoder_ckpt,
    slat_point_encoder_checkpoint=args.slat_point_encoder_ckpt,
    load_octmesh=args.run_mode != 'ss_voxel',
    device=device,
    steps=args.steps,
    cfg_strength=args.cfg_strength,
    cfg_interval=tuple(args.cfg_interval),
    rescale_t=args.rescale_t,
    ss_logit_threshold=args.ss_logit_threshold,
  )


def run_uid(
  args: argparse.Namespace,
  pipeline: Trellis2PointToOctMeshPipeline,
  subset: str,
  uid: str,
  data_root: Path,
  output_root: Path,
  resolution: int,
  num_faces: int | None,
) -> dict:
  output_subset = output_root / subset
  mesh_dir = output_subset / 'meshes' / uid
  mesh_path = mesh_dir / 'output.obj'
  soup_path = mesh_dir / 'triangle_soup.obj'
  voxel_path = output_subset / 'voxels' / f'{uid}.ply'
  point_output_path = output_subset / 'point_clouds' / f'{uid}.ply'
  if not args.overwrite:
    if args.run_mode == 'ss_voxel' and voxel_path.exists():
      return {'skipped': True, 'num_faces': num_faces, 'voxel_path': voxel_path}
    if (args.run_mode != 'ss_voxel' and mesh_path.exists() and soup_path.exists()
        and voxel_path.exists()):
      return {'skipped': True, 'num_faces': num_faces, 'mesh_path': mesh_path, 'voxel_path': voxel_path}

  point_path = data_root / subset / 'point_clouds' / args.point_cloud_name / f'{uid}.npz'
  point_cloud = load_point_cloud(point_path)
  if args.export_point_cloud:
    save_points(point_cloud[0, :, :3], point_output_path)

  coords = None
  if args.run_mode == 'slat_bvhvae':
    latent_path = data_root / subset / 'shape_latents' / args.shape_latent_name / f'{uid}.npz'
    coords = load_coords(latent_path)
    save_voxels(coords, voxel_path, resolution)

  ss_params = sampler_params(args.cfg_strength, args.ss_cfg_strength)
  if args.ss_face_cfg_strength is not None:
    ss_params['face_guidance_strength'] = args.ss_face_cfg_strength
  if args.ss_face_modulation_scale != 1.0:
    ss_params['face_modulation_scale'] = args.ss_face_modulation_scale
  slat_params = sampler_params(args.cfg_strength, args.slat_cfg_strength)
  if args.slat_face_modulation_scale != 1.0:
    slat_params['face_modulation_scale'] = args.slat_face_modulation_scale
  mesh_dir.mkdir(parents=True, exist_ok=True)
  with inference_context(args, pipeline.device.type):
    if args.run_mode == 'ss_voxel':
      result = pipeline.run_sparse_voxel(
        point_cloud,
        seed=args.seed,
        sparse_structure_sampler_params=ss_params,
        num_faces=num_faces,
      )
      num_voxels = save_voxels(result['coords'], voxel_path, resolution)
      return {
        'voxelized': True,
        'num_faces': num_faces,
        'num_voxels': num_voxels,
        'voxel_path': voxel_path,
      }

    result = pipeline.run(
      point_cloud=point_cloud,
      coords=coords,
      seed=args.seed,
      sparse_structure_sampler_params=ss_params,
      slat_sampler_params=slat_params,
      num_faces=num_faces,
      face_count_stage=args.face_count_stage,
    )

  if args.run_mode == 'full':
    save_voxels(result['slat_coords'], voxel_path, resolution)
  result['mesh'].export(mesh_path)
  result['triangle_soup'].export(soup_path)
  return {
    'decoded': True,
    'num_faces': num_faces,
    'num_voxels': int(len(result['slat_coords'])),
    'vertices': int(len(result['mesh'].vertices)),
    'faces': int(len(result['mesh'].faces)),
    'mesh_path': mesh_path,
    'voxel_path': voxel_path,
  }


def write_records(output_root: Path, run_mode: str, records: list[dict]) -> None:
  if run_mode == 'ss_voxel':
    path = output_root / 'voxels.csv'
    fieldnames = ['subset', 'sha256', 'voxelized', 'skipped', 'num_faces', 'num_voxels', 'voxel_path']
  else:
    path = output_root / 'decoded.csv'
    fieldnames = ['subset', 'sha256', 'decoded', 'skipped', 'num_faces', 'num_voxels',
                  'vertices', 'faces', 'mesh_path', 'voxel_path']
  with path.open('w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(records)
  print(f'Wrote {path} ({len(records)} rows)')


def main() -> None:
  args = parse_args()
  validate_args(args)
  device = 'cuda' if args.device == 'auto' and torch.cuda.is_available() else args.device
  if device == 'auto':
    device = 'cpu'

  data_root = Path(args.data_root)
  output_root = Path(args.output_dir)
  output_root.mkdir(parents=True, exist_ok=True)
  pipeline = build_pipeline(args, device)
  resolution = pipeline.sparse_structure_resolution
  records = []

  for subset in args.subset:
    gt_face_counts = load_gt_face_counts(data_root, subset) if args.num_faces_scale is not None else None
    for uid in tqdm(discover_uids(data_root, subset, args), desc=f'[{subset}]'):
      num_faces = args.num_faces if gt_face_counts is None else round(args.num_faces_scale * gt_face_counts[uid])
      result = run_uid(args, pipeline, subset, uid, data_root, output_root, resolution, num_faces)
      record = {'subset': subset, 'sha256': uid, **result}
      records.append({key: record.get(key, '') for key in (
        ['subset', 'sha256', 'voxelized', 'skipped', 'num_faces', 'num_voxels', 'voxel_path']
        if args.run_mode == 'ss_voxel'
        else ['subset', 'sha256', 'decoded', 'skipped', 'num_faces', 'num_voxels',
              'vertices', 'faces', 'mesh_path', 'voxel_path']
      )})
      if pipeline.device.type == 'cuda':
        torch.cuda.empty_cache()

  write_records(output_root, args.run_mode, records)


if __name__ == '__main__':
  main()
