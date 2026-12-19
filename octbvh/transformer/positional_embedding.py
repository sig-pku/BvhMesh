"""
This code was originally obtained from:
https://github.com/meta-llama/codellama/blob/main/llama/model.py
"""

import torch
import torch.nn as nn
import math
from functools import partial
from ocnn.octree import Octree
import ocnn
import numpy as np
from typing import Union

def init_3d_freqs(dim: int, num_heads: int, theta: float = 10.0, rotate: bool = True):
  freqs_x = []
  freqs_y = []
  freqs_z = []
  # (dim // 6)
  mag = 1 / (theta ** (torch.arange(0, dim, 6)[: (dim // 6)].float() / dim))
  for i in range(num_heads):
    phi = torch.rand(1) * 2 * torch.pi if rotate else torch.zeros(1)
    theta = torch.rand(1) * torch.pi / 2 if rotate else torch.zeros(1)
    # TODO: correct?
    fx = torch.cat([
        mag * torch.sin(theta) * torch.cos(phi),
        mag * torch.sin(theta) * torch.cos(torch.pi/2 + phi),
        mag * torch.sin(theta + torch.pi/2) * torch.cos(phi),
    ], dim=-1)
    fy = torch.cat([
        mag * torch.sin(theta) * torch.sin(phi),
        mag * torch.sin(theta) * torch.sin(torch.pi/2 + phi),
        mag * torch.sin(theta + torch.pi/2) * torch.sin(phi),
    ], dim=-1)
    fz = torch.cat([
        mag * torch.cos(theta),
        mag * torch.cos(theta),
        mag * torch.cos(theta + torch.pi/2),
    ], dim=-1)
    freqs_x.append(fx)
    freqs_y.append(fy)
    freqs_z.append(fz)
  freqs_x = torch.stack(freqs_x, dim=0)
  freqs_y = torch.stack(freqs_y, dim=0)
  freqs_z = torch.stack(freqs_z, dim=0)
  freqs = torch.stack([freqs_x, freqs_y, freqs_z], dim=0)
  return freqs


def compute_mixed_cis(freqs: torch.Tensor, xyz: torch.Tensor, num_heads: int):
  N = xyz.shape[0]
  head_channels = freqs.shape[1] // num_heads
  t_x, t_y, t_z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
  # No float 16 for this range
  with torch.autocast("cuda", enabled=False):
    freqs_x = (t_x.unsqueeze(-1) @
               freqs[0].unsqueeze(-2)).view(N, num_heads, head_channels).permute(1, 0, 2)
    freqs_y = (t_y.unsqueeze(-1) @
               freqs[1].unsqueeze(-2)).view(N, num_heads, head_channels).permute(1, 0, 2)
    freqs_z = (t_z.unsqueeze(-1) @
               freqs[2].unsqueeze(-2)).view(N, num_heads, head_channels).permute(1, 0, 2)
    freqs_angle = freqs_x + freqs_y + freqs_z
    cos, sin = torch.cos(freqs_angle), torch.sin(freqs_angle)
  return cos, sin


def compute_axial_cis(dim: int, xyz: torch.Tensor, theta: float = 100.0):
  freqs_x = 1.0 / (theta ** (torch.arange(0, dim, 6, device=xyz.device)
                   [: (dim // 6)].float() / dim))
  freqs_y = 1.0 / (theta ** (torch.arange(0, dim, 6, device=xyz.device)
                   [: (dim // 6)].float() / dim))
  freqs_z = 1.0 / (theta ** (torch.arange(0, dim, 6, device=xyz.device)
                   [: (dim // 6)].float() / dim))

  t_x, t_y, t_z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
  # (N, dim // 6)
  freqs_x = torch.outer(t_x, freqs_x)
  freqs_y = torch.outer(t_y, freqs_y)
  freqs_z = torch.outer(t_z, freqs_z)
  # (N, dim // 6)
  freqs_cis_x = torch.polar(torch.ones_like(freqs_x), freqs_x)
  freqs_cis_y = torch.polar(torch.ones_like(freqs_y), freqs_y)
  freqs_cis_z = torch.polar(torch.ones_like(freqs_z), freqs_z)
  return torch.cat([freqs_cis_x, freqs_cis_y, freqs_cis_z], dim=-1)


def reshape_for_broadcast(freqs_cis: torch.Tensor, x: torch.Tensor):
  ndim = x.ndim
  assert 0 <= 1 < ndim
  if freqs_cis.shape == (x.shape[-2], x.shape[-1]):
    shape = [d if i >= ndim-2 else 1 for i, d in enumerate(x.shape)]
  elif freqs_cis.shape == (x.shape[-3], x.shape[-2], x.shape[-1]):
    shape = [d if i >= ndim-3 else 1 for i, d in enumerate(x.shape)]
  return freqs_cis.view(*shape)


# def apply_rotary_emb(xq: torch.Tensor, xk: torch.Tensor, freqs_cis: torch.Tensor):
#   # (num_heads, N, dim // num_heads // 2)
#   head_channels = xq.shape[-1]
#   xq_ = torch.view_as_complex(xq.float().reshape(*xq.shape[:-1], head_channels // 2, 2))
#   xk_ = torch.view_as_complex(xk.float().reshape(*xk.shape[:-1], head_channels // 2, 2))
#   freqs_cis = reshape_for_broadcast(freqs_cis, xq_)
#   xq_out = torch.view_as_real(xq_ * freqs_cis).flatten(2)
#   xk_out = torch.view_as_real(xk_ * freqs_cis).flatten(2)
#   return xq_out.type_as(xq).to(xq.device), xk_out.type_as(xk).to(xk.device)

def apply_rotary_emb_one(x: torch.Tensor, freqs_cos: torch.Tensor, freqs_sin: torch.Tensor):
  x_r, x_i = x.float().reshape(*x.shape[:-1], -1, 2).unbind(-1)
  freqs_cos = reshape_for_broadcast(freqs_cos, x_r)
  freqs_sin = reshape_for_broadcast(freqs_sin, x_r)
  x_out_r = x_r * freqs_cos - x_i * freqs_sin
  x_out_i = x_r * freqs_sin + x_i * freqs_cos
  return torch.stack([x_out_r, x_out_i], dim=-1).flatten(2).type_as(x)


def apply_rotary_emb(xq: torch.Tensor, xk: torch.Tensor,
                     freqs_cos: torch.Tensor, freqs_sin: torch.Tensor):
  xq_out = apply_rotary_emb_one(xq, freqs_cos, freqs_sin)
  xk_out = apply_rotary_emb_one(xk, freqs_cos, freqs_sin)
  return xq_out, xk_out


class RotaryPosEmb(torch.nn.Module):
  """Multi-head Attention block with rotary position embeddings."""

  def __init__(self, config, rope_theta=100.0, rope_mixed=True):
    super().__init__()
    self.rope_mixed = rope_mixed
    self.dim = config.num_embed
    self.num_heads = config.num_heads
    self.max_depth = config.max_depth
    self.max_scale = 2 ** (self.max_depth + 1)

    if self.rope_mixed:
      self.compute_cis = partial(compute_mixed_cis, num_heads=self.num_heads)

      freqs = init_3d_freqs(
          dim=self.dim // self.num_heads, num_heads=self.num_heads, theta=rope_theta,
          rotate=True
      ).view(3, -1)
      self.freqs = nn.Parameter(freqs, requires_grad=True)
    else:
      self.compute_cis = partial(
          compute_axial_cis, dim=self.dim // self.num_heads, theta=rope_theta)

  def _compute_cis(self, pos: torch.Tensor):
    if self.rope_mixed:
      return self.compute_cis(self.freqs, pos)
    return self.compute_cis(xyz=pos)

  def forward(self, q: torch.Tensor, k: torch.Tensor,
              pos: torch.Tensor, k_pos: torch.Tensor = None):
    # Apply rotary position embedding
    Nq = q.shape[0]
    Nk = k.shape[0]
    C = self.dim
    H = self.num_heads
    q = q.view(-1, H, C // H).permute(1, 0, 2)  # (H, N, C // H)
    k = k.view(-1, H, C // H).permute(1, 0, 2)  # (H, N, C // H)

    cos, sin = self._compute_cis(pos)
    if k_pos is None:
      q, k = apply_rotary_emb(q, k, freqs_cos=cos, freqs_sin=sin)
    else:
      q = apply_rotary_emb_one(q, cos, sin)
      k_cos, k_sin = self._compute_cis(k_pos)
      k = apply_rotary_emb_one(k, k_cos, k_sin)
    q = q.permute(1, 0, 2).reshape(Nq, C)
    k = k.permute(1, 0, 2).reshape(Nk, C)

    return q, k


class SinPosEmb(torch.nn.Module):
  def __init__(self, config):
    super().__init__()
    self.num_embed = config.num_embed
    self.max_depth = config.max_depth
    self.depth_emb = torch.nn.Embedding(self.max_depth + 1, self.num_embed)

  def get_emb(self, sin_inp):
    """
    Gets a base embedding for one dimension with sin and cos intertwined
    """
    emb = torch.stack((sin_inp.sin(), sin_inp.cos()), dim=-1)
    return torch.flatten(emb, -2, -1)

  def get_3d_pos_emb(self, xyz):
    pos_x, pos_y, pos_z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    device = xyz.device

    channels = int(np.ceil(self.num_embed / 6) * 2)
    if channels % 2:
      channels += 1

    inv_freq = 1.0 / (100 ** (torch.arange(0, channels,
                      2, device=device).float() / channels))

    sin_inp_x = torch.einsum("i,j->ij", pos_x, inv_freq)
    sin_inp_y = torch.einsum("i,j->ij", pos_y, inv_freq)
    sin_inp_z = torch.einsum("i,j->ij", pos_z, inv_freq)
    emb_x = self.get_emb(sin_inp_x)
    emb_y = self.get_emb(sin_inp_y)
    emb_z = self.get_emb(sin_inp_z)
    emb = torch.zeros(
        (pos_x.shape[0], channels * 3),
        device=device,
    )
    # [xxx..., yyy..., zzz...]
    emb[:, : channels] = emb_x
    emb[:, channels: 2 * channels] = emb_y
    emb[:, 2 * channels:] = emb_z

    return emb[:, :self.num_embed]

  def forward(self, depth_idx: torch.Tensor, pos: torch.Tensor):
    depth_embedding = self.depth_emb(depth_idx)
    position_embeddings = self.get_3d_pos_emb(pos)
    position_embeddings += depth_embedding
    return position_embeddings


class AbsPosEmb(torch.nn.Module):
  def __init__(self, config):
    super().__init__()
    self.num_embed = config.num_embed
    self.max_depth = config.max_depth
    self.absolute_emb = torch.nn.Parameter(self.init_absolute_emb())
    self.depth_emb = torch.nn.Embedding(self.max_depth + 1, self.num_embed)

  def get_emb(self, sin_inp):
    """
    Gets a base embedding for one dimension with sin and cos intertwined
    """
    emb = torch.stack((sin_inp.sin(), sin_inp.cos()), dim=-1)
    return torch.flatten(emb, -2, -1)

  def init_absolute_emb(self):
    xyz = torch.arange(0, 2 ** (self.max_depth + 1)).repeat(3, 1).t()
    pos_x, pos_y, pos_z = xyz[:, 0], xyz[:, 1], xyz[:, 2]

    channels = int(np.ceil(self.num_embed / 6) * 2)
    if channels % 2:
      channels += 1

    inv_freq = 1.0 / (100 ** (torch.arange(0, channels, 2).float() / channels))

    sin_inp_x = torch.einsum("i,j->ij", pos_x, inv_freq)
    sin_inp_y = torch.einsum("i,j->ij", pos_y, inv_freq)
    sin_inp_z = torch.einsum("i,j->ij", pos_z, inv_freq)
    emb_x = self.get_emb(sin_inp_x)
    emb_y = self.get_emb(sin_inp_y)
    emb_z = self.get_emb(sin_inp_z)
    emb = torch.zeros((pos_x.shape[0], channels * 3))
    column_index = torch.arange(0, channels * 3, 3)
    emb[:, column_index] = emb_x
    emb[:, column_index + 1] = emb_y
    emb[:, column_index + 2] = emb_z

    return emb[:, :self.num_embed]

  def get_3d_pos_emb(self, xyz):
    pos_x, pos_y, pos_z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    device = xyz.device
    dtype = self.absolute_emb.dtype

    channels = int(np.ceil(self.num_embed / 6) * 2)
    if channels % 2:
      channels += 1

    # [xyz, xyz, ..., xyz]
    column_index = torch.arange(0, channels * 3, 3, device=device)
    index_x = torch.meshgrid(pos_x.long(), column_index)
    index_y = torch.meshgrid(pos_y.long(), column_index + 1)
    index_z = torch.meshgrid(pos_z.long(), column_index + 2)
    emb = torch.zeros((pos_x.shape[0], channels * 3), device=device, dtype=dtype)
    emb[:, column_index] = self.absolute_emb[index_x]
    emb[:, column_index + 1] = self.absolute_emb[index_y]
    emb[:, column_index + 2] = self.absolute_emb[index_z]
    return emb[:, :self.num_embed]

  def forward(self, depth_idx: torch.Tensor, pos: torch.Tensor):
    depth_embedding = self.depth_emb(depth_idx)
    position_embeddings = self.get_3d_pos_emb(pos)
    position_embeddings += depth_embedding
    return position_embeddings


class RMSNorm(torch.nn.Module):
  def __init__(self, dim: int, eps: float = 1e-6):
    super().__init__()
    self.eps = eps
    self.weight = nn.Parameter(torch.ones(dim))

  def _norm(self, x):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

  def forward(self, x):
    output = self._norm(x.float())
    return (output * self.weight).type_as(x)


class LayerScale(nn.Module):
  def __init__(self, dim: int, init_values: Union[float, torch.Tensor] = 1e-5, inplace: bool = False) -> None:
    super().__init__()
    self.inplace = inplace
    self.gamma = nn.Parameter(init_values * torch.ones(dim))

  def forward(self, x: torch.Tensor):
    return x.mul_(self.gamma) if self.inplace else x * self.gamma
