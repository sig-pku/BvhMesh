import os
from typing import Union
import numpy as np
import torch
import utils3d
from .components import StandardDatasetBase


def render_sparse_structure(coords: torch.Tensor, resolution: int, image_size: int = 512) -> torch.Tensor:
    coords = coords.float().cuda()
    points = coords / resolution - 0.5 + 0.5 / resolution
    colors = coords / max(resolution - 1, 1)
    yaws = [0, np.pi / 2, np.pi, 3 * np.pi / 2]
    yaw_offset = -16 / 180 * np.pi
    yaws = [y + yaw_offset for y in yaws]
    pitch = 20 / 180 * np.pi
    radius = max(1, image_size // resolution // 3)
    offset = torch.arange(-radius, radius + 1, device=coords.device)
    yy, xx = torch.meshgrid(offset, offset, indexing='ij')
    offsets = torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=-1)

    image = torch.zeros(3, image_size * 2, image_size * 2, device=coords.device)
    for j, yaw in enumerate(yaws):
        yaw = torch.tensor(float(yaw), device=coords.device)
        pitch_t = torch.tensor(float(pitch), device=coords.device)
        cy, sy = torch.cos(yaw), torch.sin(yaw)
        cp, sp = torch.cos(pitch_t), torch.sin(pitch_t)
        rot_z = torch.stack([
            torch.stack([cy, -sy, torch.zeros_like(cy)]),
            torch.stack([sy, cy, torch.zeros_like(cy)]),
            torch.stack([torch.zeros_like(cy), torch.zeros_like(cy), torch.ones_like(cy)]),
        ])
        rot_x = torch.stack([
            torch.stack([torch.ones_like(cp), torch.zeros_like(cp), torch.zeros_like(cp)]),
            torch.stack([torch.zeros_like(cp), cp, -sp]),
            torch.stack([torch.zeros_like(cp), sp, cp]),
        ])
        proj = points @ (rot_x @ rot_z).T
        pix = ((proj[:, :2] / 1.15 + 0.5) * (image_size - 1)).long()
        pix[:, 1] = image_size - 1 - pix[:, 1]
        pix = pix[:, None, :] + offsets[None]
        mask = (pix[..., 0] >= 0) & (pix[..., 0] < image_size) & (pix[..., 1] >= 0) & (pix[..., 1] < image_size)
        pix = pix[mask]
        vals = colors[:, None, :].expand(-1, offsets.shape[0], -1)[mask]
        canvas = torch.zeros(3, image_size * image_size, device=coords.device)
        flat_idx = pix[:, 1] * image_size + pix[:, 0]
        canvas.scatter_reduce_(1, flat_idx[None].expand(3, -1), vals.T, reduce='amax', include_self=True)
        tile = canvas.view(3, image_size, image_size)
        image[:, image_size * (j // 2):image_size * (j // 2 + 1), image_size * (j % 2):image_size * (j % 2 + 1)] = tile
    return image


class SparseStructure(StandardDatasetBase):
    """
    Sparse structure dataset for legacy TRELLIS sparse-structure VAE training.
    """

    def __init__(
        self,
        roots,
        resolution: int = 64,
        min_aesthetic_score: float = 5.0,
        **kwargs,
    ):
        self.resolution = resolution
        self.min_aesthetic_score = min_aesthetic_score
        self.value_range = (0, 1)

        super().__init__(roots, **kwargs)
        
    def filter_metadata(self, metadata):
        stats = {}
        metadata = metadata[metadata['voxelized'] == True]
        stats['Voxelized'] = len(metadata)
        metadata = metadata[metadata['aesthetic_score'] >= self.min_aesthetic_score]
        stats[f'Aesthetic score >= {self.min_aesthetic_score}'] = len(metadata)
        return metadata, stats

    def get_instance(self, root, instance):
        position = utils3d.io.read_ply(os.path.join(root, 'voxels', f'{instance}.ply'))[0]
        coords = ((torch.tensor(position) + 0.5) * self.resolution).int().contiguous()
        ss = torch.zeros(1, self.resolution, self.resolution, self.resolution, dtype=torch.long)
        ss[:, coords[:, 0], coords[:, 1], coords[:, 2]] = 1
        return {'ss': ss}

    @torch.no_grad()
    def visualize_sample(self, ss: Union[torch.Tensor, dict]):
        ss = ss if isinstance(ss, torch.Tensor) else ss['ss']

        images = []
        ss = ss.cuda()
        for i in range(ss.shape[0]):
            coords = torch.nonzero(ss[i, 0] > 0, as_tuple=False)
            images.append(render_sparse_structure(coords, self.resolution))
            
        return torch.stack(images)
