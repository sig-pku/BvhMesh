"""Evaluate predicted sparse-structure voxel PLYs against dataset voxel PLYs."""

import argparse
import csv
import json
import os
import sys
from pathlib import Path

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import torch
import torch.nn.functional as F
import utils3d
from PIL import Image
from scipy import linalg
from scipy.spatial import cKDTree
from tqdm import tqdm


_DINOV2_DIR = 'pretrained_models/dinov2'
_DINOV2_WEIGHTS = {
    'dinov2_vitl14_reg': 'dinov2_vitl14_reg4_pretrain.pth',
}
FID_BACKBONE = 'dinov2_vitl14_reg'
FID_IMAGE_SIZE = 518
RENDER_VIEWS = 8
RENDER_RESOLUTION = 224
RENDER_IMAGE_DIRNAME = 'render_fid'


def parse_args():
    p = argparse.ArgumentParser(description='Evaluate ss_flow voxel PLY outputs.')
    p.add_argument('--pred-root', required=True,
                   help='Root produced by tools/run_image_to_octmesh.py.')
    p.add_argument('--data-root', default='data/Objaverse')
    p.add_argument('--subset', action='append', required=True,
                   help='Dataset subset name, e.g. Toys4k. Can be repeated.')
    p.add_argument('--filelist', default='data/Objaverse/filelist/Toys4k.txt')
    p.add_argument('--resolution', type=int, default=64)
    p.add_argument('--limit', type=int, default=None)
    p.add_argument('--f1-radii', type=int, nargs='+', default=[1, 2, 3])
    p.add_argument('--skip-render-fid', action='store_true')
    p.add_argument('--output', required=True)
    p.add_argument('--fid-batch-size', type=int, default=16)
    p.add_argument('--device', default='auto')
    return p.parse_args()


def apply_filelist(uids, filelist, subset):
    if not filelist:
        return uids
    wanted = []
    seen = set()
    with open(filelist, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            sub, _, sha = line.partition('/')
            uid = sha if sha else sub
            if (not sha or sub == subset) and uid not in seen:
                wanted.append(uid)
                seen.add(uid)
    return wanted


def discover_uids(pred_root: Path, data_root: Path, subset: str, filelist: str, limit: int | None):
    pred_dir = pred_root / subset / 'voxels'
    gt_dir = data_root / subset / 'voxels'
    if not pred_dir.is_dir():
        raise FileNotFoundError(f'Prediction voxel dir not found: {pred_dir}')
    if not gt_dir.is_dir():
        raise FileNotFoundError(f'GT voxel dir not found: {gt_dir}')
    uids = sorted(p.stem for p in pred_dir.glob('*.ply'))
    uids = apply_filelist(uids, filelist, subset)
    return uids if limit is None else uids[:limit]


def points_to_coords(points: np.ndarray, resolution: int):
    coords = ((points + 0.5) * resolution).astype(np.int64)
    in_range = np.all((coords >= 0) & (coords < resolution), axis=1)
    return coords[in_range]


def ply_to_coords(path: Path, resolution: int):
    points = utils3d.io.read_ply(str(path))[0]
    if len(points) == 0:
        return np.zeros((0, 3), dtype=np.int64)
    return np.unique(points_to_coords(points, resolution), axis=0)


def coords_to_points(coords: np.ndarray, resolution: int):
    return (coords.astype(np.float32) + 0.5) / resolution - 0.5


def safe_div(num, den):
    return num / den if den > 0 else 0.0


def chamfer_distance(pred_coords: np.ndarray, gt_coords: np.ndarray, resolution: int):
    pred_points = coords_to_points(pred_coords, resolution)
    gt_points = coords_to_points(gt_coords, resolution)
    if len(pred_points) == 0 and len(gt_points) == 0:
        return 0.0
    if len(pred_points) == 0 or len(gt_points) == 0:
        return 3.0
    pred_to_gt = cKDTree(gt_points).query(pred_points)[0]
    gt_to_pred = cKDTree(pred_points).query(gt_points)[0]
    return float(np.mean(pred_to_gt ** 2) + np.mean(gt_to_pred ** 2))


def support_metrics(pred_coords: np.ndarray, gt_coords: np.ndarray, radii: list[int]):
    if len(pred_coords) == 0 and len(gt_coords) == 0:
        metrics = {'exact_precision': 1.0, 'exact_recall': 1.0, 'exact_f1': 1.0}
        for radius in radii:
            metrics.update({
                f'precision_at_{radius}_voxels': 1.0,
                f'recall_at_{radius}_voxels': 1.0,
                f'f1_at_{radius}_voxels': 1.0,
            })
        return metrics
    if len(pred_coords) == 0 or len(gt_coords) == 0:
        metrics = {'exact_precision': 0.0, 'exact_recall': 0.0, 'exact_f1': 0.0}
        for radius in radii:
            metrics.update({
                f'precision_at_{radius}_voxels': 0.0,
                f'recall_at_{radius}_voxels': 0.0,
                f'f1_at_{radius}_voxels': 0.0,
            })
        return metrics

    exact_matches = len(set(map(tuple, pred_coords)) & set(map(tuple, gt_coords)))
    exact_precision = exact_matches / len(pred_coords)
    exact_recall = exact_matches / len(gt_coords)
    metrics = {
        'exact_precision': exact_precision,
        'exact_recall': exact_recall,
        'exact_f1': safe_div(2 * exact_precision * exact_recall, exact_precision + exact_recall),
    }

    pred_to_gt = cKDTree(gt_coords).query(pred_coords)[0]
    gt_to_pred = cKDTree(pred_coords).query(gt_coords)[0]
    for radius in radii:
        precision = float(np.mean(pred_to_gt <= radius))
        recall = float(np.mean(gt_to_pred <= radius))
        metrics.update({
            f'precision_at_{radius}_voxels': precision,
            f'recall_at_{radius}_voxels': recall,
            f'f1_at_{radius}_voxels': safe_div(2 * precision * recall, precision + recall),
        })
    return metrics


def resolve_device(device: str):
    if device == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return torch.device(device)


def build_cameras(num_views: int, device: torch.device):
    yaws = np.linspace(0, 2 * np.pi, num_views + 1, dtype=np.float32)[:-1]
    pitch = np.full((num_views,), np.deg2rad(20.0), dtype=np.float32)
    radius = 2.0
    cameras = []
    for yaw, pit in zip(yaws, pitch):
        origin = np.array([
            np.sin(yaw) * np.cos(pit),
            np.cos(yaw) * np.cos(pit),
            np.sin(pit),
        ], dtype=np.float32) * radius
        forward = -origin / np.linalg.norm(origin)
        world_up = np.array([0, 0, 1], dtype=np.float32)
        right = np.cross(forward, world_up)
        right = right / np.linalg.norm(right)
        up = np.cross(right, forward)
        cameras.append((origin, right, up, forward))
    return cameras


def _load_dinov2(model_name: str):
    model = torch.hub.load(_DINOV2_DIR, model_name, source='local', pretrained=False)
    state_dict = torch.load(os.path.join(_DINOV2_DIR, _DINOV2_WEIGHTS[model_name]), map_location='cpu')
    model.load_state_dict(state_dict)
    return model


def render_voxel_images(
    coords: np.ndarray,
    cameras,
    resolution: int,
    image_size: int,
):
    points = (coords.astype(np.float32) + 0.5) / resolution - 0.5
    colors = (coords.astype(np.float32) + 0.5) / resolution
    radius = max(1, round(image_size / resolution * 0.5))
    offset = np.arange(-radius, radius + 1, dtype=np.int64)
    off_x, off_y = np.meshgrid(offset, offset, indexing='xy')
    off_x = off_x.reshape(1, -1)
    off_y = off_y.reshape(1, -1)
    focal = 0.5 / np.tan(np.deg2rad(40.0) * 0.5)
    images = []
    for origin, right, up, forward in cameras:
        cam = points - origin
        x = cam @ right
        y = cam @ up
        z = cam @ forward
        valid = z > 1e-6
        order = np.argsort(z[valid])[::-1]
        u = (x[valid][order] / z[valid][order] * focal + 0.5) * image_size
        v = (-y[valid][order] / z[valid][order] * focal + 0.5) * image_size
        image_colors = colors[valid][order]
        pixels_x = np.rint(u).astype(np.int64)[:, None] + off_x
        pixels_y = np.rint(v).astype(np.int64)[:, None] + off_y
        in_image = (
            (pixels_x >= 0) & (pixels_x < image_size) &
            (pixels_y >= 0) & (pixels_y < image_size)
        )
        image = np.zeros((3, image_size, image_size), dtype=np.float32)
        splat_colors = np.repeat(image_colors[:, None, :], off_x.shape[1], axis=1)
        image[:, pixels_y[in_image], pixels_x[in_image]] = splat_colors[in_image].T
        images.append(torch.from_numpy(image))
    return torch.stack(images)


def save_render_images(images: torch.Tensor, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    images = images.clamp(0, 1).mul(255).byte().numpy()
    for i, image in enumerate(images):
        image = np.transpose(image, (1, 2, 0))
        Image.fromarray(image).save(output_dir / f'view_{i:03d}.png')


class Dinov2FeatureExtractor:

    def __init__(self, model_name: str, image_size: int, device: torch.device):
        self.model = _load_dinov2(model_name).to(device).eval()
        self.image_size = image_size
        self.device = device
        self.mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32, device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def __call__(self, images: torch.Tensor):
        images = images.to(self.device)
        images = F.interpolate(
            images,
            size=(self.image_size, self.image_size),
            mode='bilinear',
            align_corners=False,
            antialias=True,
        )
        images = (images - self.mean) / self.std
        features = self.model(images, is_training=True)['x_prenorm']
        features = F.layer_norm(features, features.shape[-1:])
        return features[:, 0].float().cpu().numpy()


def extract_features(images: torch.Tensor, extractor, batch_size: int):
    features = []
    for i in range(0, images.shape[0], batch_size):
        features.append(extractor(images[i:i + batch_size]))
    return np.concatenate(features, axis=0)


def frechet_distance(features_a: np.ndarray, features_b: np.ndarray):
    features_a = features_a.astype(np.float64)
    features_b = features_b.astype(np.float64)
    mu_a = np.mean(features_a, axis=0)
    mu_b = np.mean(features_b, axis=0)
    sigma_a = np.cov(features_a, rowvar=False)
    sigma_b = np.cov(features_b, rowvar=False)
    diff = mu_a - mu_b
    covmean = linalg.sqrtm(sigma_a @ sigma_b)
    if not np.isfinite(covmean).all():
        offset = np.eye(sigma_a.shape[0]) * 1e-6
        covmean = linalg.sqrtm((sigma_a + offset) @ (sigma_b + offset))
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return float(diff @ diff + np.trace(sigma_a + sigma_b - 2 * covmean))


def compute_render_fid(args, valid_rows):
    device = resolve_device(args.device)
    cameras = build_cameras(RENDER_VIEWS, device)
    extractor = Dinov2FeatureExtractor(FID_BACKBONE, FID_IMAGE_SIZE, device)
    pred_features = []
    gt_features = []

    for row in tqdm(valid_rows, desc='Rendered FID'):
        pred_images = render_voxel_images(
            row['pred_coords'], cameras, args.resolution, RENDER_RESOLUTION)
        gt_images = render_voxel_images(
            row['gt_coords'], cameras, args.resolution, RENDER_RESOLUTION)
        save_render_images(
            pred_images,
            row['pred_path'].parent / RENDER_IMAGE_DIRNAME / row['sha256'],
        )
        save_render_images(
            gt_images,
            row['gt_path'].parent / RENDER_IMAGE_DIRNAME / row['sha256'],
        )
        pred_features.append(extract_features(pred_images, extractor, args.fid_batch_size))
        gt_features.append(extract_features(gt_images, extractor, args.fid_batch_size))

    pred_features = np.concatenate(pred_features, axis=0)
    gt_features = np.concatenate(gt_features, axis=0)
    return {
        'render_fid': frechet_distance(pred_features, gt_features),
        'render_fid_backbone': FID_BACKBONE,
        'render_fid_n_samples': len(valid_rows),
        'render_fid_n_images': int(pred_features.shape[0]),
        'render_backend': 'point_splat',
        'render_views': RENDER_VIEWS,
        'render_resolution': RENDER_RESOLUTION,
        'render_splat_radius': 'auto',
        'render_color_mode': 'position',
        'save_render_images': True,
        'render_image_dirname': RENDER_IMAGE_DIRNAME,
        'fid_image_size': FID_IMAGE_SIZE,
    }


def main():
    args = parse_args()
    if args.limit is not None and args.limit <= 0:
        raise ValueError('--limit must be positive')
    if any(radius < 0 for radius in args.f1_radii):
        raise ValueError('--f1-radii must be non-negative')
    pred_root = Path(args.pred_root)
    data_root = Path(args.data_root)
    output_path = Path(args.output)

    total_gt = 0
    total_pred = 0
    rows = []
    render_rows = []

    for subset in args.subset:
        uids = discover_uids(pred_root, data_root, subset, args.filelist, args.limit)
        for uid in uids:
            pred_path = pred_root / subset / 'voxels' / f'{uid}.ply'
            gt_path = data_root / subset / 'voxels' / f'{uid}.ply'
            if not pred_path.exists() or not gt_path.exists():
                rows.append({
                    'subset': subset,
                    'sha256': uid,
                    'valid': False,
                    'gt_voxels': '',
                    'pred_voxels': '',
                    'chamfer_distance': '',
                })
                continue

            pred_coords = ply_to_coords(pred_path, args.resolution)
            gt_coords = ply_to_coords(gt_path, args.resolution)
            chamfer = chamfer_distance(pred_coords, gt_coords, args.resolution)
            support = support_metrics(pred_coords, gt_coords, args.f1_radii)
            total_gt += len(gt_coords)
            total_pred += len(pred_coords)

            rows.append({
                'subset': subset,
                'sha256': uid,
                'valid': True,
                'gt_voxels': len(gt_coords),
                'pred_voxels': len(pred_coords),
                'count_ratio': safe_div(len(pred_coords), len(gt_coords)),
                'chamfer_distance': chamfer,
                **support,
            })
            render_rows.append({
                'subset': subset,
                'sha256': uid,
                'pred_path': pred_path,
                'gt_path': gt_path,
                'pred_coords': pred_coords,
                'gt_coords': gt_coords,
            })

    valid_rows = [row for row in rows if row['valid']]
    per_sample_chamfer = [row['chamfer_distance'] for row in valid_rows]
    support_metric_names = ['exact_precision', 'exact_recall', 'exact_f1']
    for radius in args.f1_radii:
        support_metric_names.extend([
            f'precision_at_{radius}_voxels',
            f'recall_at_{radius}_voxels',
            f'f1_at_{radius}_voxels',
        ])

    metrics = {
        'pred_root': args.pred_root,
        'data_root': args.data_root,
        'subsets': args.subset,
        'resolution': args.resolution,
        'num_requested': len(rows),
        'n_samples': len(valid_rows),
        'num_missing_predictions_or_gt': len(rows) - len(valid_rows),
        'num_empty_predictions': sum(row['pred_voxels'] == 0 for row in valid_rows),
        'empty_prediction_chamfer_penalty': 3.0,
        'chamfer_distance': float(np.mean(per_sample_chamfer)) if per_sample_chamfer else 0.0,
        'median_chamfer_distance': float(np.median(per_sample_chamfer)) if per_sample_chamfer else 0.0,
        'mean_gt_voxels_per_sample': safe_div(total_gt, len(valid_rows)),
        'mean_pred_voxels_per_sample': safe_div(total_pred, len(valid_rows)),
        'aggregate_count_ratio': safe_div(total_pred, total_gt),
        'mean_count_ratio': float(np.mean([row['count_ratio'] for row in valid_rows])) if valid_rows else 0.0,
    }
    metrics.update({
        name: float(np.mean([row[name] for row in valid_rows])) if valid_rows else 0.0
        for name in support_metric_names
    })
    if args.skip_render_fid:
        metrics['primary_metric'] = 'chamfer_distance'
    else:
        metrics.update(compute_render_fid(args, render_rows))
        metrics['primary_metric'] = 'render_fid'

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(metrics, f, indent=2)

    per_sample_path = output_path.with_name('per_sample.csv')
    with open(per_sample_path, 'w', newline='') as f:
        fieldnames = [
            'subset', 'sha256', 'valid', 'gt_voxels', 'pred_voxels',
            'count_ratio', 'chamfer_distance', *support_metric_names,
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {output_path}")
    print(f"Wrote {per_sample_path}")
    print(f"Chamfer Distance={metrics['chamfer_distance']:.6f}")


if __name__ == '__main__':
    main()
