from typing import Any

import torch

from ....modules import hunyuan3d_omni
from ....utils import dist_utils


class PointConditionedMixin:
  """Encode surface point clouds with a configurable Hunyuan3D-Omni encoder."""

  def __init__(
    self,
    *args,
    point_cond_model: dict,
    point_cond_dtype: str = 'bfloat16',
    point_cond_trainable: bool = False,
    **kwargs,
  ):
    self.point_cond_model_config = point_cond_model
    self.point_cond_dtype = getattr(torch, point_cond_dtype)
    self.point_cond_trainable = point_cond_trainable
    self.point_cond_model = None
    super().__init__(*args, **kwargs)

  def _init_point_cond_model(self) -> None:
    with dist_utils.local_master_first():
      config = self.point_cond_model_config
      self.point_cond_model = getattr(hunyuan3d_omni, config['name'])(**config['args'])
      self.point_cond_model.to(device=self.device, dtype=self.point_cond_dtype)
      if not self.point_cond_trainable:
        self.point_cond_model.requires_grad_(False)
        self.point_cond_model.eval()

  def init_models_and_more(self, **kwargs) -> None:
    self._init_point_cond_model()
    if self.point_cond_trainable:
      self.models['point_cond_model'] = self.point_cond_model
    super().init_models_and_more(**kwargs)

  def encode_point_cloud(self, point_cloud: torch.Tensor) -> torch.Tensor:
    if self.point_cond_trainable:
      return self.training_models['point_cond_model'](point_cloud)
    with torch.no_grad():
      return self.point_cond_model(point_cloud)

  def get_cond(self, cond: torch.Tensor, **kwargs) -> Any:
    cond = self.encode_point_cloud(cond)
    kwargs['neg_cond'] = torch.zeros_like(cond)
    return super().get_cond(cond, **kwargs)

  def get_inference_cond(self, cond: torch.Tensor, **kwargs) -> dict:
    cond = self.encode_point_cloud(cond)
    kwargs['neg_cond'] = torch.zeros_like(cond)
    return super().get_inference_cond(cond, **kwargs)

  def vis_cond(self, cond: torch.Tensor, **kwargs) -> dict:
    return {}
