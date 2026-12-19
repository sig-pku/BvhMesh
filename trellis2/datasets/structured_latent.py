import os
from typing import *
import numpy as np
import torch
from .components import StandardDatasetBase, ImageConditionedMixin
from ..modules.sparse.basic import SparseTensor
from ..utils.data_utils import load_balanced_group_indices


class SLatVisMixin:
    def __init__(
        self,
        *args,
        octbvh_dec_path: Optional[str] = None,
        octbvh_dec_ckpt: Optional[str] = None,
        **kwargs
    ):
        super().__init__(*args, **kwargs)
        self.octbvh_dec = None
        self.octbvh_dec_cfg = None
        self.octbvh_dec_path = octbvh_dec_path
        self.octbvh_dec_ckpt = octbvh_dec_ckpt

    def _loading_octbvh_dec(self):
        if self.octbvh_dec is not None:
            return
        from octbvh.utils.inference import load_vae_from_logdir
        self.octbvh_dec, self.octbvh_dec_cfg = load_vae_from_logdir(
            self.octbvh_dec_path, self.octbvh_dec_ckpt,
            device='cuda',
            strict=False,
        )

    def _delete_octbvh_dec(self):
        del self.octbvh_dec
        self.octbvh_dec = None
        self.octbvh_dec_cfg = None

    @torch.no_grad()
    def decode_latent(self, z):
        self._loading_octbvh_dec()
        if self.normalization is not None:
            z = z * self.std.to(z.device) + self.mean.to(z.device)

        from octbvh.utils.inference import latent_to_mesh
        decoder = self.octbvh_dec
        cfg = self.octbvh_dec_cfg
        device = z.feats.device
        meshes = []
        for i in range(z.shape[0]):
            sel = z.layout[i]
            feats_i = z.feats[sel].float()
            coords_i = z.coords[sel, 1:].long()
            triangle_soup, _, octbvh = latent_to_mesh(
                decoder, cfg, feats_i, coords_i, device, sort=True)
            meshes.append(triangle_soup)
            del octbvh
            torch.cuda.empty_cache()

        self._delete_octbvh_dec()
        return meshes
    
    
class SLat(SLatVisMixin, StandardDatasetBase):
    """
    structured latent V2 dataset
    
    Args:
        roots (str): path to the dataset
        min_aesthetic_score (float): minimum aesthetic score
        max_tokens (int): maximum number of tokens
        latent_key (str): key of the latent to be used
        normalization (dict): normalization stats
        octbvh_dec_path (str): path to the OctBVH VAE log directory
        octbvh_dec_ckpt (str): OctBVH VAE checkpoint name
    """
    def __init__(self,
        roots: str,
        *,
        min_aesthetic_score: float = 5.0,
        max_tokens: int = 32768,
        latent_key: str = 'shape_latent',
        normalization: Optional[dict] = None,
        filelist: Optional[str] = None,
        octbvh_dec_path: Optional[str] = None,
        octbvh_dec_ckpt: Optional[str] = None,
    ):
        self.normalization = normalization
        self.min_aesthetic_score = min_aesthetic_score
        self.max_tokens = max_tokens
        self.latent_key = latent_key
        self.value_range = (0, 1)
        
        super().__init__(
            roots,
            octbvh_dec_path=octbvh_dec_path,
            octbvh_dec_ckpt=octbvh_dec_ckpt,
            filelist=filelist,
        )

        self.loads = self._resolve_loads()
        
        if self.normalization is not None:
            self.mean = torch.tensor(self.normalization['mean']).reshape(1, -1)
            self.std = torch.tensor(self.normalization['std']).reshape(1, -1)
      
    def _resolve_loads(self):
        return [self.metadata.loc[sha256, f'{self.latent_key}_tokens'] for _, sha256 in self.instances]

    def filter_metadata(self, metadata):
        stats = {}
        metadata = metadata[metadata[f'{self.latent_key}_encoded'] == True]
        stats['With latent'] = len(metadata)
        metadata = metadata[metadata['aesthetic_score'] >= self.min_aesthetic_score]
        stats[f'Aesthetic score >= {self.min_aesthetic_score}'] = len(metadata)
        metadata = metadata[metadata[f'{self.latent_key}_tokens'] <= self.max_tokens]
        stats[f'Num tokens <= {self.max_tokens}'] = len(metadata)
        return metadata, stats

    def get_instance(self, root, instance):
        data = np.load(os.path.join(root[self.latent_key], f'{instance}.npz'))
        coords = torch.tensor(data['coords']).int()
        feats = torch.tensor(data['feats']).float()
        if self.normalization is not None:
            feats = (feats - self.mean) / self.std
        return {
            'coords': coords,
            'feats': feats,
        }
        
    @staticmethod
    def collate_fn(batch, split_size=None):
        if split_size is None:
            group_idx = [list(range(len(batch)))]
        else:
            group_idx = load_balanced_group_indices([b['coords'].shape[0] for b in batch], split_size)
        packs = []
        for group in group_idx:
            sub_batch = [batch[i] for i in group]
            pack = {}
            coords = []
            feats = []
            layout = []
            start = 0
            for i, b in enumerate(sub_batch):
                coords.append(torch.cat([torch.full((b['coords'].shape[0], 1), i, dtype=torch.int32), b['coords']], dim=-1))
                feats.append(b['feats'])
                layout.append(slice(start, start + b['coords'].shape[0]))
                start += b['coords'].shape[0]
            coords = torch.cat(coords)
            feats = torch.cat(feats)
            pack['x_0'] = SparseTensor(
                coords=coords,
                feats=feats,
            )
            pack['x_0']._shape = torch.Size([len(group), *sub_batch[0]['feats'].shape[1:]])
            pack['x_0'].register_spatial_cache('layout', layout)
            
            # collate other data
            keys = [k for k in sub_batch[0].keys() if k not in ['coords', 'feats']]
            for k in keys:
                if isinstance(sub_batch[0][k], torch.Tensor):
                    pack[k] = torch.stack([b[k] for b in sub_batch])
                elif isinstance(sub_batch[0][k], list):
                    pack[k] = sum([b[k] for b in sub_batch], [])
                else:
                    pack[k] = [b[k] for b in sub_batch]
                    
            packs.append(pack)
          
        if split_size is None:
            return packs[0]
        return packs


class ImageConditionedSLat(ImageConditionedMixin, SLat):
    """
    Image conditioned structured latent dataset
    """
    pass
