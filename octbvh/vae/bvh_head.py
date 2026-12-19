from typing import Optional, List

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from octbvh.utils.loss_utils import (
    bbox_diou_loss, tri_normal_loss, tri_angle_loss,
    tri_edge_loss, tri_area_loss, cyclic_min_tri_loss,
    tri_match_edge_loss)
from octbvh.utils.mesh_utils import quantize_coords, dequantize_coords
from ..transformer.octformer import MLP


class LinearHead(nn.Module):

  def __init__(self, in_channels: int, num_coords: int):
    super().__init__()
    self.num_coords = num_coords
    self.linear = nn.Linear(in_channels, num_coords)

  def forward(self, x: torch.Tensor, target: torch.Tensor = None,
              mask: torch.Tensor = None, prefix: str = '',
              training: bool = True, **kwargs):
    if not training:
      return self.generate(x), {}
    pred = self.linear(x)
    return pred, self._loss(pred, target, mask, prefix, **kwargs)

  @torch.no_grad()
  def generate(self, x: torch.Tensor) -> torch.Tensor:
    return self.linear(x)

  def _loss(self, pred: torch.Tensor, target: torch.Tensor,
            mask: torch.Tensor, name: str, **kwargs) -> dict:
    if mask is None or not mask.any():
      return {}
    pred_m, target_m = pred[mask], target[mask]
    prefix, depth = name.split('_')
    if self.num_coords == 9:
      losses = {f'{prefix}_mse_loss_{depth}': F.mse_loss(pred_m, target_m)}
      # cyclic_min_tri_loss(pred_m, target_m, base='mse')
      losses[f'{prefix}_normal_loss_{depth}'] = tri_normal_loss(pred_m, target_m)
      losses[f'{prefix}_angle_loss_{depth}'] = tri_angle_loss(pred_m, target_m)
      losses[f'{prefix}_edge_loss_{depth}'] = tri_edge_loss(pred_m, target_m)
      losses[f'{prefix}_area_loss_{depth}'] = tri_area_loss(pred_m, target_m)

      face_to_node = kwargs.get('face_to_node')
      gt_edge_pairs = kwargs.get('gt_edge_pairs')
      gt_octbvh = kwargs.get('gt_octbvh')
      if (face_to_node is not None and gt_edge_pairs is not None
          and gt_octbvh is not None):
        losses[f'{prefix}_match_edge_loss_{depth}'] = tri_match_edge_loss(
            pred, face_to_node, gt_edge_pairs, gt_octbvh, int(depth))
    else:
      losses = {f'{prefix}_mse_loss_{depth}': F.mse_loss(pred_m, target_m)}
      if self.num_coords == 6:
        losses[f'{prefix}_diou_loss_{depth}'] = bbox_diou_loss(
            pred_m, target_m, input_format='xyzxyz')
    return losses




class CausalMLPHead(nn.Module):

  def __init__(self, in_channels: int, num_coords: int, depth: int,
               coord_mode: str = 'center'):
    super().__init__()
    self.in_channels = in_channels
    self.num_coords = num_coords
    self.depth = depth
    self.coord_mode = coord_mode
    if coord_mode == 'boundary':
      self.scale = (1 << depth) + 1  # tokens 0..2^depth (inclusive)
    else:
      self.scale = 1 << depth         # tokens 0..2^depth-1

    self.heads = nn.ModuleList()
    self.embs = nn.ModuleList()
    for i in range(num_coords):
      self.heads.append(MLP(in_channels * (i + 1), self.scale, self.scale))
      if i < num_coords - 1:
        self.embs.append(nn.Embedding(self.scale, in_channels))

  def _run_causal(self, x: torch.Tensor,
                  target_tokens: torch.Tensor = None) -> List[torch.Tensor]:
    logits_list = []
    for i in range(self.num_coords):
      logits = self.heads[i](x)
      logits_list.append(logits)
      if i < self.num_coords - 1:
        prev = target_tokens[..., i] if target_tokens is not None \
            else logits.argmax(dim=-1)
        x = torch.cat([x, self.embs[i](prev)], dim=-1)
    return logits_list

  def forward(self, x: torch.Tensor, target: torch.Tensor = None,
              mask: torch.Tensor = None, prefix: str = '',
              training: bool = True, **kwargs):
    if not training:
      return self.generate(x), {}
    target_tokens = quantize_coords(target, self.depth, coord_mode=self.coord_mode)
    logits_list = self._run_causal(x, target_tokens)
    pred_tokens = torch.stack([lg.argmax(dim=-1) for lg in logits_list], dim=-1)
    pred = dequantize_coords(pred_tokens, self.depth, coord_mode=self.coord_mode)
    return pred, self._loss(logits_list, target_tokens, mask, prefix)

  @torch.no_grad()
  def generate(self, x: torch.Tensor,
               temperature: float = 0.5, top_k: int = 5) -> torch.Tensor:
    pred_tokens = []
    for i in range(self.num_coords):
      logits = self.heads[i](x) / temperature
      probs = torch.softmax(logits, dim=-1)
      topk_probs, topk_idx = torch.topk(probs, k=top_k, dim=-1)
      topk_probs = topk_probs / topk_probs.sum(dim=-1, keepdim=True)
      sampled = torch.multinomial(topk_probs, num_samples=1)
      token = torch.gather(topk_idx, -1, sampled).squeeze(-1)
      pred_tokens.append(token)
      if i < self.num_coords - 1:
        x = torch.cat([x, self.embs[i](token)], dim=-1)
    return dequantize_coords(
        torch.stack(pred_tokens, dim=-1), self.depth,
        coord_mode=self.coord_mode)

  def _loss(self, logits_list: List[torch.Tensor], target_tokens: torch.Tensor,
            mask: torch.Tensor, name: str) -> dict:
    if target_tokens is None or mask is None or not mask.any():
      return {}
    logits = torch.stack(logits_list, dim=1)[mask]
    target_tokens = target_tokens[mask]
    ce_loss = F.cross_entropy(
        logits.reshape(-1, self.scale), target_tokens.reshape(-1))
    accuracy = (logits.argmax(dim=-1) == target_tokens).float().mean()
    prefix, depth = name.split('_')
    return {f'{prefix}_ce_loss_{depth}': ce_loss, f'{prefix}_accuracy_{depth}': accuracy}


class TimestepEmbedder(nn.Module):
  """Sinusoidal timestep embedding -> MLP, following JiT."""

  def __init__(self, hidden_size: int, freq_dim: int = 256):
    super().__init__()
    self.mlp = nn.Sequential(
        nn.Linear(freq_dim, hidden_size),
        nn.SiLU(),
        nn.Linear(hidden_size, hidden_size),
    )
    self.freq_dim = freq_dim

  @staticmethod
  def sinusoidal_embedding(t: torch.Tensor, dim: int,
                           max_period: float = 10000.0):
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) *
        torch.arange(half, dtype=torch.float32, device=t.device) / half
    )
    args = t.unsqueeze(-1).float() * freqs
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
      emb = torch.cat([emb, torch.zeros_like(emb[..., :1])], dim=-1)
    return emb

  def forward(self, t: torch.Tensor):
    return self.mlp(self.sinusoidal_embedding(t, self.freq_dim))


class MLPResBlock(nn.Module):
  """Residual MLP block with adaLN time conditioning."""

  def __init__(self, channels: int, cond_channels: int):
    super().__init__()
    self.norm = nn.LayerNorm(channels, elementwise_affine=False, eps=1e-6)
    self.linear1 = nn.Linear(channels, channels * 4)
    self.linear2 = nn.Linear(channels * 4, channels)
    self.cond_proj = nn.Linear(cond_channels, channels * 2)
    # zero-init output
    nn.init.zeros_(self.linear2.weight)
    nn.init.zeros_(self.linear2.bias)

  def forward(self, x: torch.Tensor, cond: torch.Tensor):
    shift, scale = self.cond_proj(cond).chunk(2, dim=-1)
    h = self.norm(x) * (1 + scale) + shift
    h = F.silu(self.linear1(h))
    h = self.linear2(h)
    return x + h


class FlowHead(nn.Module):
  """Flow matching head with x0 prediction, using MLP ResBlocks."""

  def __init__(self, in_channels: int, num_coords: int,
               hidden_channels: int = 256, num_blocks: int = 4,
               t_eps: float = 1e-3, flow_steps: int = 20,
               noise_scale: float = 1.0,
               P_mean: float = -0.8, P_std: float = 0.8):
    super().__init__()
    self.num_coords = num_coords
    self.hidden_channels = hidden_channels
    self.t_eps = t_eps
    self.flow_steps = flow_steps
    self.noise_scale = noise_scale
    self.P_mean = P_mean
    self.P_std = P_std

    self.input_proj = nn.Linear(in_channels + num_coords, hidden_channels)
    self.t_embedder = TimestepEmbedder(hidden_channels)
    self.blocks = nn.ModuleList([
        MLPResBlock(hidden_channels, hidden_channels)
        for _ in range(num_blocks)
    ])
    self.output_proj = nn.Linear(hidden_channels, num_coords)
    nn.init.zeros_(self.output_proj.weight)
    nn.init.zeros_(self.output_proj.bias)

  def _denoise(self, z_t: torch.Tensor, t: torch.Tensor,
               cond: torch.Tensor) -> torch.Tensor:
    """Predict x0 from noisy z_t conditioned on decoder features."""
    h = self.input_proj(torch.cat([z_t, cond], dim=-1))
    t_emb = self.t_embedder(t)
    for block in self.blocks:
      h = block(h, t_emb)
    return self.output_proj(h)

  def _sample_t(self, n: int, device):
    z = torch.randn(n, device=device) * self.P_std + self.P_mean
    return torch.sigmoid(z)

  def forward(self, x: torch.Tensor, target: torch.Tensor = None,
              mask: torch.Tensor = None, prefix: str = '',
              training: bool = True, **kwargs):
    if not training:
      return self.generate(x), {}

    # per-node random timestep
    t = self._sample_t(x.shape[0], x.device)              # [N]
    t_expand = t.unsqueeze(-1)                             # [N, 1]
    noise = torch.randn_like(target) * self.noise_scale
    z_t = t_expand * target + (1 - t_expand) * noise      # [N, C]

    x0_pred = self._denoise(z_t, t, x)
    return x0_pred, self._loss(x0_pred, z_t, target, t_expand, mask, prefix)

  @torch.no_grad()
  def generate(self, x: torch.Tensor,
               steps: int = None) -> torch.Tensor:
    steps = steps or self.flow_steps
    z = torch.randn(x.shape[0], self.num_coords,
                    device=x.device) * self.noise_scale
    timesteps = torch.linspace(0.0, 1.0, steps + 1, device=x.device)

    for i in range(steps):
      t_val = timesteps[i]
      t_next = timesteps[i + 1]
      t = t_val.expand(x.shape[0])
      x0_pred = self._denoise(z, t, x)
      v = (x0_pred - z) / (1 - t_val).clamp_min(self.t_eps)
      z = z + (t_next - t_val) * v
    return z

  def _loss(self, x0_pred: torch.Tensor, z_t: torch.Tensor,
            target: torch.Tensor, t: torch.Tensor,
            mask: torch.Tensor, name: str) -> dict:
    if mask is None or not mask.any():
      return {}
    # velocity loss (JiT style)
    denom = (1 - t).clamp_min(self.t_eps)
    v_target = (target - z_t) / denom
    v_pred = (x0_pred - z_t) / denom
    v_target_m = v_target[mask]
    v_pred_m = v_pred[mask]
    flow_loss = F.mse_loss(v_pred_m, v_target_m)

    prefix, depth = name.split('_')
    losses = {f'{prefix}_flow_loss_{depth}': flow_loss}
    # auxiliary geometry losses on x0 prediction
    # pred_m, target_m = x0_pred[mask], target[mask]
    # if self.num_coords == 9:
    #   losses[f'{prefix}_vert_loss_{depth}'] = tri_vert_loss(pred_m, target_m)
    #   losses[f'{prefix}_normal_loss_{depth}'] = tri_normal_loss(pred_m, target_m)
    #   losses[f'{prefix}_angle_loss_{depth}'] = tri_angle_loss(pred_m, target_m)
    #   losses[f'{prefix}_edge_loss_{depth}'] = tri_edge_loss(pred_m, target_m)
    #   losses[f'{prefix}_area_loss_{depth}'] = tri_area_loss(pred_m, target_m)
    return losses