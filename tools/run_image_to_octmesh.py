"""Run TRELLIS2 image-conditioned ss/slat/OctBVH inference on dataset uids.

Modes:
  ss_voxel   : image -> ss_flow + ss_vae decoder -> voxel PLY
  slat_bvhvae: disk shape_latent coords -> slat_flow -> OctBVH/OctEdge mesh
  bvhvae     : disk shape_latent coords + feats -> OctBVH/OctEdge mesh
  full       : image -> ss_flow -> voxel PLY -> slat_flow -> OctBVH/OctEdge mesh
"""

import argparse
import csv
import json
import os
import sys
from contextlib import nullcontext
from pathlib import Path

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import torch
import utils3d
from PIL import Image
from tqdm import tqdm

from trellis2.pipelines import Trellis2ImageToOctMeshPipeline


def parse_args():
    p = argparse.ArgumentParser(description='Run ss voxel / slat / OctBVH inference.')
    p.add_argument('--run-mode', choices=['ss_voxel', 'slat_bvhvae', 'bvhvae', 'full'],
                   default='ss_voxel')
    p.add_argument('--data-root', default='data/Objaverse')
    p.add_argument('--subset', action='append', required=True)
    p.add_argument('--shape-latent-name', default='octbvh')
    p.add_argument('--filelist', default=None)
    p.add_argument('--limit', type=int, default=None)
    p.add_argument('--view', type=int, default=5)

    p.add_argument('--ss-flow-config',
                   default='configs/trellis2/gen/ss_flow_img_dit_1_3B_64_bf16.json')
    p.add_argument('--ss-flow-ckpt',
                   default='checkpoints/image_to_mesh/ss_flow.pt')
    p.add_argument('--ss-vae-config',
                   default='configs/trellis2/scvae/ss_vae_conv3d_16l8_fp16.json')
    p.add_argument('--ss-vae-decoder-ckpt',
                   default='checkpoints/ss_vae/ss_vae_decoder.pt')

    p.add_argument('--slat-flow-config',
                   default='configs/trellis2/gen/slat_flow_img2octbvh_bf16.json')
    p.add_argument('--slat-flow-ckpt',
                   default='checkpoints/image_to_mesh/slat_flow.pt')

    p.add_argument('--octbvh-config', default='configs/bvhvae.yaml')
    p.add_argument('--octbvh-logdir', default=None)
    p.add_argument('--octbvh-ckpt', default='checkpoints/octbvh_vae/octbvh_vae.pth')
    p.add_argument('--octedge-config', default='configs/octedge_bvh.yaml')
    p.add_argument('--octedge-ckpt', default='checkpoints/edgematch/edgematch.pth')

    p.add_argument('--steps', type=int, default=25)
    p.add_argument('--cfg-strength', type=float, default=5.0)
    p.add_argument('--ss-cfg-strength', type=float, default=None)
    p.add_argument('--slat-cfg-strength', type=float, default=None)
    p.add_argument('--cfg-interval', type=float, nargs=2, default=(0.5, 1.0))
    p.add_argument('--rescale-t', type=float, default=3.0)
    p.add_argument('--num-faces', type=int, default=None,
                   help='Target face count. Required by flows trained with a face count condition.')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--output-dir', default='outputs/image_to_octmesh')
    p.add_argument('--overwrite', action='store_true')
    p.add_argument('--export-cond', action='store_true', default=True)
    p.add_argument('--device', default='auto')
    p.add_argument('--amp-dtype', choices=['none', 'float16', 'bfloat16'], default='none')
    return p.parse_args()


def validate_args(args):
    if args.run_mode in ['ss_voxel', 'full']:
        if not args.ss_flow_ckpt or not args.ss_vae_decoder_ckpt:
            raise SystemExit('--ss-flow-ckpt and --ss-vae-decoder-ckpt are required')
    if args.run_mode in ['slat_bvhvae', 'full'] and not args.slat_flow_ckpt:
        raise SystemExit('--slat-flow-ckpt is required for slat_bvhvae/full')


def cfg_resolution(config_path: str):
    with open(config_path, 'r') as f:
        return json.load(f)['dataset']['args']['resolution']


def apply_filelist(uids, filelist, subset, limit):
    if filelist:
        wanted = set()
        with open(filelist, 'r') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                sub, _, sha = line.partition('/')
                if sha:
                    if sub == subset:
                        wanted.add(sha)
                else:
                    wanted.add(sub)
        uids = [uid for uid in uids if uid in wanted]
    if limit is not None:
        uids = uids[:limit]
    return uids


def uids_from_filelist(filelist, subset, limit):
    uids = []
    with open(filelist, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            sub, _, sha = line.partition('/')
            if sha:
                if sub == subset:
                    uids.append(sha)
            else:
                uids.append(sub)
            if limit is not None and len(uids) >= limit:
                break
    return uids


def discover_uids(root: Path, subset: str, args):
    if args.filelist:
        return uids_from_filelist(args.filelist, subset, args.limit)
    if args.run_mode in ['ss_voxel', 'full']:
        renders_root = root / subset / 'renders_cond'
        if not renders_root.is_dir():
            raise FileNotFoundError(f'Renders dir not found: {renders_root}')
        uids = sorted(p.name for p in renders_root.iterdir() if p.is_dir())
    else:
        latent_dir = root / subset / 'shape_latents' / args.shape_latent_name
        if not latent_dir.is_dir():
            raise FileNotFoundError(f'Shape latent dir not found: {latent_dir}')
        uids = sorted(p.stem for p in latent_dir.glob('*.npz'))
    return apply_filelist(uids, args.filelist, subset, args.limit)


def load_npz(npz_path: Path, want_coords: bool, want_feats: bool):
    coords, feats = None, None
    with np.load(npz_path) as data:
        if want_coords:
            coords = torch.from_numpy(data['coords']).int()
        if want_feats:
            feats = torch.from_numpy(data['feats']).float()
    return coords, feats


def load_cond_image(renders_root: Path, uid: str, view: int):
    metadata_path = renders_root / uid / 'transforms.json'
    if metadata_path.exists():
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
        frame = metadata['frames'][view % len(metadata['frames'])]
        path = renders_root / uid / frame['file_path']
    else:
        path = renders_root / uid / f'{view:03d}.png'
    if not path.exists():
        raise FileNotFoundError(f'Cond image not found: {path}')
    return Image.open(path)


def save_voxel_ply(coords: torch.Tensor, output_path: Path, resolution: int):
    coords = coords.detach().cpu().float()
    points = ((coords + 0.5) / resolution - 0.5).numpy()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    utils3d.io.write_ply(str(output_path), points)
    return len(points)


def build_pipeline(args, device):
    use_ss_flow = args.run_mode in ['ss_voxel', 'full']
    use_slat_flow = args.run_mode in ['slat_bvhvae', 'full']
    return Trellis2ImageToOctMeshPipeline.from_components(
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
        load_octmesh=args.run_mode in ['slat_bvhvae', 'bvhvae', 'full'],
        device=device,
        steps=args.steps,
        cfg_strength=args.cfg_strength,
        cfg_interval=tuple(args.cfg_interval),
        rescale_t=args.rescale_t,
    )


def should_skip(args, mesh_path: Path, soup_path: Path, voxel_path: Path):
    if args.overwrite:
        return False
    if args.run_mode == 'ss_voxel':
        return voxel_path.exists()
    return (mesh_path.exists() and soup_path.exists()
            and (args.run_mode == 'bvhvae' or voxel_path.exists()))


def inference_context(args, device: str):
    if args.amp_dtype == 'none' or device != 'cuda':
        return nullcontext()
    dtype = {'float16': torch.float16, 'bfloat16': torch.bfloat16}[args.amp_dtype]
    return torch.autocast(device_type='cuda', dtype=dtype)


def sampler_params(cfg_strength: float):
    return {'guidance_strength': cfg_strength}


def ss_sampler_params(args):
    cfg_strength = args.cfg_strength if args.ss_cfg_strength is None else args.ss_cfg_strength
    return sampler_params(cfg_strength)


def slat_sampler_params(args):
    cfg_strength = args.cfg_strength if args.slat_cfg_strength is None else args.slat_cfg_strength
    return sampler_params(cfg_strength)


def run_uid(args, pipeline, subset: str, uid: str, data_root: Path, output_root: Path, resolution: int):
    latent_path = data_root / subset / 'shape_latents' / args.shape_latent_name / f'{uid}.npz'
    renders_root = data_root / subset / 'renders_cond'
    out_subset_dir = output_root / subset
    out_dir = out_subset_dir / 'meshes' / uid
    mesh_path = out_dir / 'output.obj'
    soup_path = out_dir / 'triangle_soup.obj'
    voxel_path = out_subset_dir / 'voxels' / f'{uid}.ply'
    cond_path = out_subset_dir / 'renders_cond' / uid / 'cond.png'

    if should_skip(args, mesh_path, soup_path, voxel_path):
        return {'skipped': True, 'mesh_path': mesh_path, 'voxel_path': voxel_path}

    coords, feats = None, None
    if args.run_mode in ['slat_bvhvae', 'bvhvae']:
        coords, feats = load_npz(
            latent_path,
            want_coords=True,
            want_feats=args.run_mode == 'bvhvae',
        )

    cond_image = None
    if args.run_mode in ['ss_voxel', 'slat_bvhvae', 'full']:
        cond_image = load_cond_image(renders_root, uid, args.view)

    out_dir.mkdir(parents=True, exist_ok=True)

    with inference_context(args, pipeline.device.type):
        result = None
        if args.run_mode == 'ss_voxel':
            ss = pipeline.run_sparse_voxel(
                cond_image,
                seed=args.seed,
                sparse_structure_sampler_params=ss_sampler_params(args),
                preprocess_image=True,
                num_faces=args.num_faces,
            )
            coords = ss['coords']
            cond_image = ss['cond_image']
            num_voxels = save_voxel_ply(coords, voxel_path, resolution)
            if args.export_cond:
                cond_path.parent.mkdir(parents=True, exist_ok=True)
                cond_image.save(cond_path)
            return {
                'voxelized': True,
                'num_voxels': num_voxels,
                'voxel_path': voxel_path,
            }
        elif args.run_mode == 'full':
            result = pipeline.run(
                image=cond_image,
                seed=args.seed,
                sparse_structure_sampler_params=ss_sampler_params(args),
                slat_sampler_params=slat_sampler_params(args),
                preprocess_image=True,
                num_faces=args.num_faces,
            )
            coords = result['slat_coords']
            save_voxel_ply(coords, voxel_path, resolution)
            if args.export_cond and result.get('cond_image') is not None:
                cond_path.parent.mkdir(parents=True, exist_ok=True)
                result['cond_image'].save(cond_path)
        elif args.run_mode == 'slat_bvhvae':
            save_voxel_ply(coords, voxel_path, resolution)

        if result is None:
            result = pipeline.run(
                image=cond_image,
                coords=coords,
                feats=feats,
                seed=args.seed,
                sparse_structure_sampler_params=ss_sampler_params(args),
                slat_sampler_params=slat_sampler_params(args),
                preprocess_image=True,
                num_faces=args.num_faces,
            )
    result['mesh'].export(mesh_path)
    result['triangle_soup'].export(soup_path)
    if args.export_cond and result.get('cond_image') is not None:
        result['cond_image'].save(out_dir / 'cond.png')

    return {
        'decoded': True,
        'vertices': int(len(result['mesh'].vertices)),
        'faces': int(len(result['mesh'].faces)),
        'mesh_path': mesh_path,
        'voxel_path': voxel_path if args.run_mode != 'bvhvae' else '',
    }


def append_record(records, args, subset, uid, result):
    if args.run_mode == 'ss_voxel':
        records.append({
            'subset': subset,
            'sha256': uid,
            'voxelized': result.get('voxelized', True),
            'skipped': result.get('skipped', False),
            'num_voxels': result.get('num_voxels', ''),
            'voxel_path': str(result.get('voxel_path', '')),
        })
    else:
        records.append({
            'subset': subset,
            'sha256': uid,
            'decoded': result.get('decoded', True),
            'skipped': result.get('skipped', False),
            'vertices': result.get('vertices', ''),
            'faces': result.get('faces', ''),
            'mesh_path': str(result.get('mesh_path', '')),
            'voxel_path': str(result.get('voxel_path', '')),
        })


def write_records(output_root: Path, args, records):
    csv_path = output_root / ('voxels.csv' if args.run_mode == 'ss_voxel' else 'decoded.csv')
    if args.run_mode == 'ss_voxel':
        fieldnames = ['subset', 'sha256', 'voxelized', 'skipped', 'num_voxels', 'voxel_path']
    else:
        fieldnames = ['subset', 'sha256', 'decoded', 'skipped', 'vertices', 'faces', 'mesh_path', 'voxel_path']
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)
    print(f'Wrote {csv_path} ({len(records)} rows)')


def main():
    args = parse_args()
    validate_args(args)

    device = 'cuda' if args.device == 'auto' and torch.cuda.is_available() else args.device
    if device == 'auto':
        device = 'cpu'

    data_root = Path(args.data_root)
    output_root = Path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    pipeline = build_pipeline(args, device)
    resolution = cfg_resolution(args.ss_vae_config)
    records = []

    print(f'Run mode: {args.run_mode}')
    for subset in args.subset:
        uids = discover_uids(data_root, subset, args)
        for uid in tqdm(uids, desc=f'[{subset}]'):
            try:
                result = run_uid(args, pipeline, subset, uid, data_root, output_root, resolution)
            except FileNotFoundError as e:
                print(f'[skip] {subset}/{uid}: {e}')
                result = {'decoded': False, 'voxelized': False, 'skipped': True}
            append_record(records, args, subset, uid, result)
            if device == 'cuda':
                torch.cuda.empty_cache()

    write_records(output_root, args, records)


if __name__ == '__main__':
    main()
