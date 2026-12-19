"""Image-conditioned sparse-structure and OctBVH inference with TRELLIS2 modules."""

from typing import *
import json

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from yacs.config import CfgNode

from . import samplers
from .base import Pipeline
from .. import models as trellis2_models
from ..modules import sparse as sp
from ..modules import image_feature_extractor
from ..trainers.flow_matching.mixins.image_conditioned import DinoV2FeatureExtractor

from octbvh.utils.inference import (
    build_triangle_soup,
    latent_to_mesh,
    load_config,
    load_octedge,
    load_vae,
    load_vae_from_logdir,
    octedge_stitch_mesh,
)


def _load_flow_denoiser(config_path: str, ckpt_path: str, device: torch.device) -> tuple[nn.Module, dict]:
    with open(config_path, 'r') as f:
        cfg = json.load(f)
    denoiser_cfg = cfg['models']['denoiser']
    model = getattr(trellis2_models, denoiser_cfg['name'])(**denoiser_cfg['args'])
    state_dict = torch.load(ckpt_path, map_location='cpu', weights_only=True)
    model.load_state_dict(state_dict)
    return model.eval().to(device), cfg


def _load_ss_decoder(config_path: str, ckpt_path: str, device: torch.device) -> nn.Module:
    with open(config_path, 'r') as f:
        cfg = json.load(f)
    dec_cfg = cfg['models']['decoder']
    model = getattr(trellis2_models, dec_cfg['name'])(**dec_cfg['args'])
    state_dict = torch.load(ckpt_path, map_location='cpu', weights_only=True)
    model.load_state_dict(state_dict)
    return model.eval().to(device)


def _flow_sampler_args(flow_cfg: dict, sigma_min: float) -> dict:
    trainer_args = flow_cfg['trainer']['args']
    assert trainer_args.get('prediction_type', 'v') == 'v', \
        'trellis2 FlowEulerGuidanceIntervalSampler expects v-prediction flow checkpoints'
    return {
        'sigma_min': trainer_args.get('sigma_min', sigma_min),
    }


def _flow_image_size(flow_cfg: dict) -> int:
    return flow_cfg['dataset']['args']['image_size']


def _load_image_cond_model(image_cond_model: Union[str, dict]):
    if isinstance(image_cond_model, str):
        return DinoV2FeatureExtractor(image_cond_model, local=True)
    return getattr(image_feature_extractor, image_cond_model['name'])(**image_cond_model['args'])


class Trellis2ImageToOctMeshPipeline(Pipeline):
    """Image -> ss_flow/ss_vae sparse voxels -> optional SLat/OctBVH mesh."""

    def __init__(
        self,
        models: dict[str, nn.Module] = None,
        sparse_structure_sampler: samplers.Sampler = None,
        slat_sampler: samplers.Sampler = None,
        sparse_structure_sampler_params: dict = None,
        slat_sampler_params: dict = None,
        slat_normalization: dict = None,
        image_cond_models: dict[str, Callable] = None,
        image_sizes: dict[str, int] = None,
        sparse_structure_resolution: int = 64,
        ss_logit_threshold: float = 0.0,
        octbvh_cfg: CfgNode = None,
        octedge_cfg: CfgNode = None,
    ):
        if models is None:
            return
        super().__init__(models)
        self.sparse_structure_sampler = sparse_structure_sampler
        self.slat_sampler = slat_sampler
        self.sparse_structure_sampler_params = sparse_structure_sampler_params or {}
        self.slat_sampler_params = slat_sampler_params or {}
        self.slat_normalization = slat_normalization
        self.image_cond_models = image_cond_models or {}
        self.image_sizes = image_sizes or {}
        self.sparse_structure_resolution = sparse_structure_resolution
        self.ss_logit_threshold = ss_logit_threshold
        self.octbvh_cfg = octbvh_cfg
        self.octedge_cfg = octedge_cfg
        self._device = self.device
        for model in self.image_cond_models.values():
            model.to(self._device)

    @classmethod
    def from_components(
        cls,
        octbvh_logdir: Optional[str] = None,
        octbvh_ckpt: Optional[str] = None,
        octedge_config: str = 'configs/octedge_bvh.yaml',
        octedge_ckpt: Optional[str] = None,
        octbvh_config: Optional[str] = None,
        slat_flow_config: Optional[str] = None,
        slat_flow_ckpt: Optional[str] = None,
        ss_flow_config: Optional[str] = None,
        ss_flow_ckpt: Optional[str] = None,
        ss_vae_config: Optional[str] = None,
        ss_vae_decoder_ckpt: Optional[str] = None,
        load_octmesh: bool = False,
        device: str = 'cuda',
        steps: int = 25,
        cfg_strength: float = 5.0,
        cfg_interval: tuple[float, float] = (0.5, 1.0),
        rescale_t: float = 3.0,
        sigma_min: float = 1e-5,
        ss_logit_threshold: float = 0.0,
    ) -> "Trellis2ImageToOctMeshPipeline":
        device = torch.device(device)
        models: dict[str, nn.Module] = {}
        octbvh_cfg = None
        octedge_cfg = None
        image_cond_configs: dict[str, Union[str, dict]] = {}
        image_sizes: dict[str, int] = {}
        sparse_structure_resolution = 64
        ss_sampler_args = {'sigma_min': sigma_min}
        slat_sampler_args = {'sigma_min': sigma_min}
        slat_normalization = None

        if slat_flow_ckpt is not None:
            assert slat_flow_config is not None, '--slat-flow-config is required when --slat-flow-ckpt is given'
            slat_flow_model, slat_flow_cfg = _load_flow_denoiser(slat_flow_config, slat_flow_ckpt, device)
            models['slat_flow_model'] = slat_flow_model
            slat_sampler_args = _flow_sampler_args(slat_flow_cfg, sigma_min)
            slat_normalization = slat_flow_cfg['dataset']['args']['normalization']
            image_cond_configs['slat'] = slat_flow_cfg['trainer']['args']['image_cond_model']
            image_sizes['slat'] = _flow_image_size(slat_flow_cfg)

        if ss_flow_ckpt is not None:
            assert ss_flow_config is not None, '--ss-flow-config is required when --ss-flow-ckpt is given'
            assert ss_vae_config is not None and ss_vae_decoder_ckpt is not None, \
                '--ss-vae-config and --ss-vae-decoder-ckpt are required when --ss-flow-ckpt is given'
            ss_flow_model, ss_flow_cfg = _load_flow_denoiser(ss_flow_config, ss_flow_ckpt, device)
            models['sparse_structure_flow_model'] = ss_flow_model
            models['sparse_structure_decoder'] = _load_ss_decoder(ss_vae_config, ss_vae_decoder_ckpt, device)
            ss_sampler_args = _flow_sampler_args(ss_flow_cfg, sigma_min)
            image_cond_configs['ss'] = ss_flow_cfg['trainer']['args']['image_cond_model']
            image_sizes['ss'] = _flow_image_size(ss_flow_cfg)
            with open(ss_vae_config, 'r') as f:
                sparse_structure_resolution = json.load(f)['dataset']['args']['resolution']

        image_cond_models = {
            stage: _load_image_cond_model(config)
            for stage, config in image_cond_configs.items()
        }

        if load_octmesh:
            if octbvh_config is not None:
                octbvh_cfg = load_config(octbvh_config)
                octbvh_vae = load_vae(octbvh_cfg, octbvh_ckpt, device=device)
            else:
                octbvh_vae, octbvh_cfg = load_vae_from_logdir(octbvh_logdir, octbvh_ckpt, device=device)
            models['octbvh_vae'] = octbvh_vae.eval()
            models['octedge'], octedge_cfg = load_octedge(octedge_config, device, ckpt=octedge_ckpt)

        sampler_params = dict(
            steps=steps,
            guidance_strength=cfg_strength,
            guidance_interval=tuple(cfg_interval),
            rescale_t=rescale_t,
        )
        ss_sampler = samplers.FlowEulerGuidanceIntervalSampler(**ss_sampler_args)
        slat_sampler = samplers.FlowEulerGuidanceIntervalSampler(**slat_sampler_args)

        return cls(
            models=models,
            sparse_structure_sampler=ss_sampler,
            slat_sampler=slat_sampler,
            sparse_structure_sampler_params=dict(sampler_params),
            slat_sampler_params=dict(sampler_params),
            slat_normalization=slat_normalization,
            image_cond_models=image_cond_models,
            image_sizes=image_sizes,
            sparse_structure_resolution=sparse_structure_resolution,
            ss_logit_threshold=ss_logit_threshold,
            octbvh_cfg=octbvh_cfg,
            octedge_cfg=octedge_cfg,
        )

    def to(self, device: torch.device) -> None:
        self._device = torch.device(device)
        super().to(self._device)
        for model in self.image_cond_models.values():
            model.to(self._device)

    def preprocess_image(self, input: Image.Image, image_size: int) -> Image.Image:
        has_alpha = False
        if input.mode == 'RGBA':
            alpha = np.array(input)[:, :, 3]
            if not np.all(alpha == 255):
                has_alpha = True
        max_size = max(input.size)
        scale = min(1, 1024 / max_size)
        if scale < 1:
            input = input.resize((int(input.width * scale), int(input.height * scale)), Image.Resampling.LANCZOS)
        if has_alpha:
            output = input
        else:
            import rembg
            input = input.convert('RGB')
            output = rembg.remove(input)
        output_np = np.array(output)
        alpha = output_np[:, :, 3]
        bbox = np.argwhere(alpha > 0.8 * 255)
        if bbox.shape[0] == 0:
            # Training crops rendered conditions using every non-zero alpha pixel.
            # Fall back to the same rule for fully translucent assets.
            bbox = np.argwhere(alpha > 0)
        if bbox.shape[0] == 0:
            raise ValueError('empty foreground mask after image preprocessing')
        bbox = np.min(bbox[:, 1]), np.min(bbox[:, 0]), np.max(bbox[:, 1]), np.max(bbox[:, 0])
        center = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2
        size = max(bbox[2] - bbox[0], bbox[3] - bbox[1])
        size = int(size * 1)
        bbox = center[0] - size // 2, center[1] - size // 2, center[0] + size // 2, center[1] + size // 2
        output = output.crop(bbox)  # type: ignore
        output = output.resize((image_size, image_size), Image.Resampling.LANCZOS)
        output = np.array(output).astype(np.float32) / 255
        output = output[:, :, :3] * output[:, :, 3:4]
        return Image.fromarray((output * 255).astype(np.uint8))

    def get_cond(
        self,
        image: Union[torch.Tensor, list[Image.Image]],
        flow: str,
    ) -> dict:
        image_cond_model = self.image_cond_models[flow]
        image_size = self.image_sizes[flow]
        if hasattr(image_cond_model, 'image_size'):
            image_cond_model.image_size = image_size
        cond = image_cond_model(image)
        neg_cond = torch.zeros_like(cond)
        return {
            'cond': cond,
            'neg_cond': neg_cond,
        }

    def _prepare_image_cond(
        self,
        image: Optional[Image.Image],
        preprocess_image: bool = True,
        flow: str = 'ss',
    ) -> tuple[Optional[Image.Image], Optional[dict[str, torch.Tensor]]]:
        if image is None:
            return None, None
        if preprocess_image:
            image = self.preprocess_image(image, self.image_sizes[flow])
        return image, self.get_cond([image], flow)

    def _batch_coords(self, coords: torch.Tensor) -> torch.Tensor:
        coords = coords.to(self.device).int()
        if coords.shape[1] == 3:
            coords = torch.cat([
                torch.zeros(coords.shape[0], 1, dtype=torch.int32, device=self.device),
                coords,
            ], dim=1)
        return coords

    def _face_count_kwargs(self, model, num_faces: Optional[int], num_samples: int) -> dict:
        """Build the num_faces kwarg for a flow model, if it was trained with one.

        ``neg_num_faces`` is the null count (0) used only on the unconditional CFG
        branch, so ``guidance_strength`` amplifies the face count instead of letting
        it cancel out of the guidance difference.
        """
        if not getattr(model, 'use_face_count_cond', False):
            assert num_faces is None, \
                'num_faces was given but this flow model was trained without a face count condition'
            return {}
        assert num_faces is not None, \
            'this flow model requires num_faces; pass --num-faces'
        # 0 is the null sentinel, so a request of 0 would silently mean "unconditional".
        assert num_faces > 0, f'num_faces must be positive, got {num_faces}'
        return {
            'num_faces': torch.full((num_samples,), float(num_faces), device=self.device),
            'neg_num_faces': torch.zeros(num_samples, device=self.device),
        }

    def sample_sparse_structure(
        self,
        cond: dict,
        num_samples: int = 1,
        sampler_params: dict = None,
        num_faces: Optional[int] = None,
    ) -> torch.Tensor:
        flow_model = self.models['sparse_structure_flow_model']
        reso = flow_model.resolution
        noise = torch.randn(num_samples, flow_model.in_channels, reso, reso, reso).to(self.device)
        sampler_params = {**self.sparse_structure_sampler_params, **(sampler_params or {})}
        z_s = self.sparse_structure_sampler.sample(
            flow_model,
            noise,
            **cond,
            **sampler_params,
            **self._face_count_kwargs(flow_model, num_faces, num_samples),
            verbose=True,
            tqdm_desc='Sampling sparse structure',
        ).samples

        decoder = self.models['sparse_structure_decoder']
        decoded = decoder(z_s) > self.ss_logit_threshold
        if self.sparse_structure_resolution != decoded.shape[2]:
            ratio = decoded.shape[2] // self.sparse_structure_resolution
            decoded = torch.nn.functional.max_pool3d(decoded.float(), ratio, ratio, 0) > 0.5
        return torch.argwhere(decoded)[:, [0, 2, 3, 4]].int()

    def _resolve_coords(
        self,
        cond: Optional[dict[str, torch.Tensor]],
        coords: Optional[torch.Tensor],
        num_samples: int,
        sparse_structure_sampler_params: Optional[dict],
        num_faces: Optional[int] = None,
    ) -> torch.Tensor:
        if coords is not None:
            return self._batch_coords(coords)
        assert 'sparse_structure_flow_model' in self.models, \
            'coords must be provided when ss_flow is not loaded'
        return self.sample_sparse_structure(
            cond, num_samples, sparse_structure_sampler_params, num_faces=num_faces)

    @torch.no_grad()
    def run_sparse_voxel(
        self,
        image: Optional[Image.Image],
        coords: Optional[torch.Tensor] = None,
        num_samples: int = 1,
        seed: int = 42,
        sparse_structure_sampler_params: Optional[dict] = None,
        preprocess_image: bool = True,
        num_faces: Optional[int] = None,
    ) -> dict[str, Any]:
        image, cond = self._prepare_image_cond(image, preprocess_image, flow='ss')
        torch.manual_seed(seed)
        coords = self._resolve_coords(
            cond, coords, num_samples, sparse_structure_sampler_params, num_faces=num_faces)
        coords = coords[:, 1:] if coords.shape[1] == 4 else coords
        return {
            'coords': coords.detach().cpu(),
            'cond_image': image,
        }

    def sample_slat(
        self,
        cond: dict,
        coords: torch.Tensor,
        sampler_params: dict = None,
        num_faces: Optional[int] = None,
    ) -> sp.SparseTensor:
        flow_model = self.models['slat_flow_model']
        noise = sp.SparseTensor(
            feats=torch.randn(coords.shape[0], flow_model.in_channels).to(self.device),
            coords=coords,
        )
        sampler_params = {**self.slat_sampler_params, **(sampler_params or {})}
        num_samples = int(coords[:, 0].max().item()) + 1
        slat = self.slat_sampler.sample(
            flow_model,
            noise,
            **cond,
            **sampler_params,
            **self._face_count_kwargs(flow_model, num_faces, num_samples),
            verbose=True,
            tqdm_desc='Sampling SLat',
        ).samples

        std = torch.tensor(self.slat_normalization['std'])[None].to(slat.device)
        mean = torch.tensor(self.slat_normalization['mean'])[None].to(slat.device)
        return slat * std + mean

    @torch.no_grad()
    def decode_to_mesh(
        self,
        feats: torch.Tensor,
        coords: torch.Tensor,
    ) -> dict[str, Any]:
        with torch.autocast(device_type=self.device.type, enabled=False):
            triangle_soup, _, octbvh_out = latent_to_mesh(
                self.models['octbvh_vae'], self.octbvh_cfg,
                feats.float(), coords, self.device, sort=True)
            face_to_vpos, _ = build_triangle_soup(octbvh_out)
            if self.octedge_cfg.MODEL.name == 'octedge_bvh':
                mesh, _ = octedge_stitch_mesh(
                    self.models['octedge'], self.octedge_cfg, face_to_vpos, self.device)
            else:
                mesh = self.models['octedge'].reconstruct_mesh(face_to_vpos)
        return {
            'mesh': mesh,
            'triangle_soup': triangle_soup,
            'face_to_vpos': face_to_vpos.detach().cpu(),
            'octbvh_out': octbvh_out,
        }

    @torch.no_grad()
    def run(
        self,
        image: Optional[Image.Image],
        coords: Optional[torch.Tensor] = None,
        feats: Optional[torch.Tensor] = None,
        num_samples: int = 1,
        seed: int = 42,
        sparse_structure_sampler_params: Optional[dict] = None,
        slat_sampler_params: Optional[dict] = None,
        preprocess_image: bool = True,
        num_faces: Optional[int] = None,
    ) -> dict[str, Any]:
        ss_image, ss_cond = (
            self._prepare_image_cond(image, preprocess_image, flow='ss')
            if coords is None else (None, None)
        )
        slat_image, slat_cond = (
            self._prepare_image_cond(image, preprocess_image, flow='slat')
            if 'slat_flow_model' in self.models else (ss_image, ss_cond)
        )
        torch.manual_seed(seed)
        coords = self._resolve_coords(
            ss_cond, coords, num_samples, sparse_structure_sampler_params, num_faces=num_faces)

        if 'slat_flow_model' in self.models:
            slat = self.sample_slat(slat_cond, coords, slat_sampler_params, num_faces=num_faces)
        else:
            assert feats is not None, 'feats must be provided when slat_flow is not loaded'
            slat = sp.SparseTensor(
                feats=feats.to(self.device).float(),
                coords=coords,
            )

        slat_coords = slat.coords[:, 1:]
        decoded = self.decode_to_mesh(slat.feats, slat_coords)
        decoded['slat_coords'] = slat_coords.detach().cpu()
        decoded['slat_feats'] = slat.feats.detach().cpu()
        decoded['cond_image'] = slat_image or ss_image
        return decoded
