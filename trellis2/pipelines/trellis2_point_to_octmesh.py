"""Point-cloud-conditioned sparse-structure and OctBVH inference."""

import copy
import json
import math
from typing import Any, Literal, Optional

import torch
import torch.nn as nn

from . import samplers
from .trellis2_image_to_octmesh import (
  Trellis2ImageToOctMeshPipeline,
  _flow_sampler_args,
  _load_flow_denoiser,
  _load_ss_decoder,
)
from ..modules import hunyuan3d_omni
from ..modules import sparse as sp

from octbvh.utils.inference import load_config, load_octedge, load_vae, load_vae_from_logdir


class Trellis2PointToOctMeshPipeline(Trellis2ImageToOctMeshPipeline):
  """Point cloud -> SS Flow -> SLat Flow -> OctBVH/OctEdge mesh."""

  def __init__(
    self,
    *,
    point_cond_models: dict[str, nn.Module],
    point_cond_dtypes: dict[str, torch.dtype],
    **kwargs,
  ):
    super().__init__(image_cond_models={}, image_sizes={}, **kwargs)
    self.point_cond_models = point_cond_models
    self.point_cond_dtypes = point_cond_dtypes
    for stage, model in self.point_cond_models.items():
      model.to(device=self.device, dtype=self.point_cond_dtypes[stage])
      model.eval()

  @classmethod
  def from_components(
    cls,
    octbvh_logdir: Optional[str] = None,
    octbvh_ckpt: Optional[str] = None,
    octedge_config: str = 'configs/octedge_bvh.yaml',
    octbvh_config: Optional[str] = None,
    slat_flow_config: Optional[str] = None,
    slat_flow_ckpt: Optional[str] = None,
    ss_flow_config: Optional[str] = None,
    ss_flow_ckpt: Optional[str] = None,
    ss_vae_config: Optional[str] = None,
    ss_vae_decoder_ckpt: Optional[str] = None,
    point_encoder_checkpoint: Optional[str] = None,
    ss_point_encoder_checkpoint: Optional[str] = None,
    slat_point_encoder_checkpoint: Optional[str] = None,
    load_octmesh: bool = False,
    device: str = 'cuda',
    steps: int = 50,
    cfg_strength: float = 3.0,
    cfg_interval: tuple[float, float] = (0.0, 1.0),
    rescale_t: float = 1.0,
    sigma_min: float = 1e-5,
    ss_logit_threshold: float = 0.0,
    octedge_ckpt: Optional[str] = None,
  ) -> 'Trellis2PointToOctMeshPipeline':
    device_obj = torch.device(device)
    models: dict[str, nn.Module] = {}
    point_cond_configs = {}
    point_cond_dtypes = {}
    octbvh_cfg = None
    octedge_cfg = None
    sparse_structure_resolution = 64
    ss_sampler_args = {'sigma_min': sigma_min}
    slat_sampler_args = {'sigma_min': sigma_min}
    slat_normalization = None

    if slat_flow_ckpt is not None:
      if slat_flow_config is None:
        raise ValueError('--slat-flow-config is required when --slat-flow-ckpt is given')
      slat_flow_model, slat_flow_cfg = _load_flow_denoiser(slat_flow_config, slat_flow_ckpt, device_obj)
      models['slat_flow_model'] = slat_flow_model
      slat_sampler_args = _flow_sampler_args(slat_flow_cfg, sigma_min)
      slat_normalization = slat_flow_cfg['dataset']['args']['normalization']
      point_cond_configs['slat'] = slat_flow_cfg['trainer']['args']['point_cond_model']
      point_cond_dtypes['slat'] = getattr(torch, slat_flow_cfg['trainer']['args']['point_cond_dtype'])

    if ss_flow_ckpt is not None:
      if ss_flow_config is None:
        raise ValueError('--ss-flow-config is required when --ss-flow-ckpt is given')
      if ss_vae_config is None or ss_vae_decoder_ckpt is None:
        raise ValueError('--ss-vae-config and --ss-vae-decoder-ckpt are required with SS Flow')
      ss_flow_model, ss_flow_cfg = _load_flow_denoiser(ss_flow_config, ss_flow_ckpt, device_obj)
      models['sparse_structure_flow_model'] = ss_flow_model
      models['sparse_structure_decoder'] = _load_ss_decoder(ss_vae_config, ss_vae_decoder_ckpt, device_obj)
      ss_sampler_args = _flow_sampler_args(ss_flow_cfg, sigma_min)
      point_cond_configs['ss'] = ss_flow_cfg['trainer']['args']['point_cond_model']
      point_cond_dtypes['ss'] = getattr(torch, ss_flow_cfg['trainer']['args']['point_cond_dtype'])
      with open(ss_vae_config, 'r') as f:
        sparse_structure_resolution = json.load(f)['dataset']['args']['resolution']

    if not point_cond_configs:
      raise ValueError('At least one point-conditioned Flow checkpoint is required')

    point_encoder_checkpoints = {
      'ss': ss_point_encoder_checkpoint or point_encoder_checkpoint,
      'slat': slat_point_encoder_checkpoint or point_encoder_checkpoint,
    }
    point_cond_models = {}
    for stage, config in point_cond_configs.items():
      config = copy.deepcopy(config)
      checkpoint = point_encoder_checkpoints[stage]
      if checkpoint is not None:
        config['args']['checkpoint_path'] = checkpoint
      point_cond_models[stage] = getattr(hunyuan3d_omni, config['name'])(**config['args'])
      print(f'Loaded {stage} point encoder from {config["args"]["checkpoint_path"]}')

    if load_octmesh:
      if octbvh_config is not None:
        octbvh_cfg = load_config(octbvh_config)
        octbvh_vae = load_vae(octbvh_cfg, octbvh_ckpt, device=device_obj)
      else:
        octbvh_vae, octbvh_cfg = load_vae_from_logdir(octbvh_logdir, octbvh_ckpt, device=device_obj)
      models['octbvh_vae'] = octbvh_vae.eval()
      models['octedge'], octedge_cfg = load_octedge(octedge_config, device_obj, ckpt=octedge_ckpt)

    sampler_params = {
      'steps': steps,
      'guidance_strength': cfg_strength,
      'guidance_interval': tuple(cfg_interval),
      'rescale_t': rescale_t,
    }
    return cls(
      models=models,
      sparse_structure_sampler=samplers.FlowEulerGuidanceIntervalSampler(**ss_sampler_args),
      slat_sampler=samplers.FlowEulerGuidanceIntervalSampler(**slat_sampler_args),
      sparse_structure_sampler_params=dict(sampler_params),
      slat_sampler_params=dict(sampler_params),
      slat_normalization=slat_normalization,
      sparse_structure_resolution=sparse_structure_resolution,
      ss_logit_threshold=ss_logit_threshold,
      octbvh_cfg=octbvh_cfg,
      octedge_cfg=octedge_cfg,
      point_cond_models=point_cond_models,
      point_cond_dtypes=point_cond_dtypes,
    )

  def to(self, device: torch.device) -> None:
    super().to(device)
    for stage, model in self.point_cond_models.items():
      model.to(device=self.device, dtype=self.point_cond_dtypes[stage])

  @torch.no_grad()
  def get_point_cond(self, point_cloud: torch.Tensor, stage: str) -> dict[str, torch.Tensor]:
    cond = self.point_cond_models[stage](point_cloud.to(self.device))
    flow_model = self.models['sparse_structure_flow_model' if stage == 'ss' else 'slat_flow_model']
    cond = cond.to(dtype=next(flow_model.parameters()).dtype)
    return {
      'cond': cond,
      'neg_cond': torch.zeros_like(cond),
    }

  def _validate_ss_face_controls(self, coords, sampler_params) -> None:
    params = {**self.sparse_structure_sampler_params, **(sampler_params or {})}
    face_cfg = params.get('face_guidance_strength')
    face_scale = params.get('face_modulation_scale', 1.0)
    for name, value in (('face_guidance_strength', face_cfg), ('face_modulation_scale', face_scale)):
      if value is not None and (not math.isfinite(value) or value < 0):
        raise ValueError(f'{name} must be finite and nonnegative')
    if face_cfg is not None or face_scale != 1.0:
      if coords is not None:
        raise ValueError('SS face controls cannot be used when coords bypass SS Flow')
      model = self.models['sparse_structure_flow_model']
      if not model.use_face_count_cond:
        raise ValueError('SS face controls require a face-conditioned SS Flow')

  def _validate_slat_face_controls(self, sampler_params, slat_num_faces) -> None:
    params = {**self.slat_sampler_params, **(sampler_params or {})}
    face_scale = params.get('face_modulation_scale', 1.0)
    if not math.isfinite(face_scale) or face_scale < 0:
      raise ValueError('face_modulation_scale must be finite and nonnegative')
    if face_scale != 1.0:
      if slat_num_faces is None:
        raise ValueError('SLat face controls require a face count reaching SLat Flow')
      if not self.models['slat_flow_model'].use_face_count_cond:
        raise ValueError('SLat face controls require a face-conditioned SLat Flow')

  @torch.no_grad()
  def run_sparse_voxel(
    self,
    point_cloud: torch.Tensor,
    coords: Optional[torch.Tensor] = None,
    num_samples: int = 1,
    seed: int = 42,
    sparse_structure_sampler_params: Optional[dict] = None,
    num_faces: Optional[int] = None,
  ) -> dict[str, Any]:
    self._validate_ss_face_controls(coords, sparse_structure_sampler_params)
    if coords is not None and num_faces is not None:
      raise ValueError('num_faces cannot control SS Flow when coords are provided')
    if coords is None:
      self._face_count_kwargs(self.models['sparse_structure_flow_model'], num_faces, num_samples)
    torch.manual_seed(seed)
    cond = self.get_point_cond(point_cloud, 'ss')
    coords = self._resolve_coords(
      cond, coords, num_samples, sparse_structure_sampler_params, num_faces=num_faces)
    coords = coords[:, 1:] if coords.shape[1] == 4 else coords
    return {
      'coords': coords.detach().cpu(),
      'cond_point_cloud': point_cloud.detach().cpu(),
    }

  @torch.no_grad()
  def run(
    self,
    point_cloud: torch.Tensor,
    coords: Optional[torch.Tensor] = None,
    feats: Optional[torch.Tensor] = None,
    num_samples: int = 1,
    seed: int = 42,
    sparse_structure_sampler_params: Optional[dict] = None,
    slat_sampler_params: Optional[dict] = None,
    num_faces: Optional[int] = None,
    face_count_stage: Literal['both', 'ss'] = 'both',
  ) -> dict[str, Any]:
    if face_count_stage not in ('both', 'ss'):
      raise ValueError(f'Unknown face_count_stage: {face_count_stage}')
    self._validate_ss_face_controls(coords, sparse_structure_sampler_params)
    if face_count_stage == 'ss' and coords is not None:
      raise ValueError('SS-only face conditioning requires sampling SS Flow, not supplied coords')
    slat_num_faces = num_faces if face_count_stage == 'both' else None
    if coords is None:
      self._face_count_kwargs(self.models['sparse_structure_flow_model'], num_faces, num_samples)
    if 'slat_flow_model' in self.models:
      self._validate_slat_face_controls(slat_sampler_params, slat_num_faces)
      self._face_count_kwargs(self.models['slat_flow_model'], slat_num_faces, num_samples)
    torch.manual_seed(seed)
    ss_cond = self.get_point_cond(point_cloud, 'ss') if coords is None else None
    slat_cond = self.get_point_cond(point_cloud, 'slat')
    coords = self._resolve_coords(
      ss_cond,
      coords,
      num_samples,
      sparse_structure_sampler_params,
      num_faces=num_faces,
    )

    if 'slat_flow_model' in self.models:
      slat = self.sample_slat(slat_cond, coords, slat_sampler_params, num_faces=slat_num_faces)
    else:
      if feats is None:
        raise ValueError('feats must be provided when SLat Flow is not loaded')
      slat = sp.SparseTensor(feats=feats.to(self.device).float(), coords=coords)

    slat_coords = slat.coords[:, 1:]
    decoded = self.decode_to_mesh(slat.feats, slat_coords)
    decoded['slat_coords'] = slat_coords.detach().cpu()
    decoded['slat_feats'] = slat.feats.detach().cpu()
    decoded['cond_point_cloud'] = point_cloud.detach().cpu()
    return decoded
