"""Hunyuan3D-Omni Shape VAE point encoder.

Adapted from Tencent's Hunyuan3D-Omni implementation and modified to use a
repository-local encoder module with PyTorch3D farthest-point sampling.
The module hierarchy follows Tencent's Hunyuan3D-Omni implementation so the
official VAE ``sal.encoder.*`` weights load without conversion. See
``third_party/hunyuan3d_omni`` for the upstream license and notice.
"""

import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
  from pytorch3d.ops import sample_farthest_points
except ImportError:
  def sample_farthest_points(
    points: torch.Tensor,
    lengths: torch.Tensor = None,
    K: int = 50,
    random_start_point: bool = False,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-PyTorch farthest-point sampling matching pytorch3d.ops.sample_farthest_points."""
    batch_size, num_points, dims = points.shape
    device = points.device
    num_samples = int(K)
    indices = torch.empty((batch_size, num_samples), dtype=torch.long, device=device)
    if random_start_point:
      farthest = torch.randint(0, num_points, (batch_size,), dtype=torch.long, device=device)
    else:
      farthest = torch.zeros((batch_size,), dtype=torch.long, device=device)
    min_dist = torch.full((batch_size, num_points), float('inf'), dtype=points.dtype, device=device)
    batch_idx = torch.arange(batch_size, device=device)
    for i in range(num_samples):
      indices[:, i] = farthest
      centroid = points[batch_idx, farthest].unsqueeze(1)
      dist = ((points - centroid) ** 2).sum(dim=-1)
      min_dist = torch.minimum(min_dist, dist)
      farthest = min_dist.argmax(dim=-1)
    gathered = torch.gather(points, 1, indices.unsqueeze(-1).expand(-1, -1, dims))
    return gathered, indices


def init_linear(layer: nn.Linear, stddev: float) -> None:
  nn.init.normal_(layer.weight, std=stddev)
  if layer.bias is not None:
    nn.init.constant_(layer.bias, 0.0)


class FourierEmbedder(nn.Module):
  def __init__(
    self,
    num_freqs: int = 8,
    input_dim: int = 3,
    include_input: bool = True,
    include_pi: bool = False,
  ):
    super().__init__()
    frequencies = 2.0 ** torch.arange(num_freqs, dtype=torch.float32)
    if include_pi:
      frequencies *= torch.pi
    self.register_buffer('frequencies', frequencies, persistent=False)
    self.include_input = include_input
    self.num_freqs = num_freqs
    self.out_dim = input_dim * (num_freqs * 2 + int(include_input or num_freqs == 0))

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    if self.num_freqs == 0:
      return x
    embed = (x[..., None].contiguous() * self.frequencies).view(*x.shape[:-1], -1)
    encoded = (embed.sin(), embed.cos())
    return torch.cat((x, *encoded), dim=-1) if self.include_input else torch.cat(encoded, dim=-1)


def scaled_dot_product_attention(
  q: torch.Tensor,
  k: torch.Tensor,
  v: torch.Tensor,
) -> torch.Tensor:
  q = q.transpose(1, 2)
  k = k.transpose(1, 2)
  v = v.transpose(1, 2)
  return F.scaled_dot_product_attention(q, k, v).transpose(1, 2)


class QKVMultiheadAttention(nn.Module):
  def __init__(self, *, heads: int, width: int, qk_norm: bool):
    super().__init__()
    self.heads = heads
    head_dim = width // heads
    self.q_norm = nn.LayerNorm(head_dim, elementwise_affine=True, eps=1e-6) if qk_norm else nn.Identity()
    self.k_norm = nn.LayerNorm(head_dim, elementwise_affine=True, eps=1e-6) if qk_norm else nn.Identity()

  def forward(self, qkv: torch.Tensor) -> torch.Tensor:
    batch_size, num_tokens, width = qkv.shape
    head_dim = width // self.heads // 3
    qkv = qkv.view(batch_size, num_tokens, self.heads, head_dim * 3)
    q, k, v = torch.split(qkv, head_dim, dim=-1)
    output = scaled_dot_product_attention(self.q_norm(q), self.k_norm(k), v)
    return output.reshape(batch_size, num_tokens, -1)


class MultiheadAttention(nn.Module):
  def __init__(self, *, width: int, heads: int, init_scale: float, qkv_bias: bool, qk_norm: bool):
    super().__init__()
    self.c_qkv = nn.Linear(width, width * 3, bias=qkv_bias)
    self.c_proj = nn.Linear(width, width)
    self.attention = QKVMultiheadAttention(heads=heads, width=width, qk_norm=qk_norm)
    init_linear(self.c_qkv, init_scale)
    init_linear(self.c_proj, init_scale)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.c_proj(self.attention(self.c_qkv(x)))


class MLP(nn.Module):
  def __init__(self, *, width: int, init_scale: float, expand_ratio: int = 4):
    super().__init__()
    self.width = width
    self.c_fc = nn.Linear(width, width * expand_ratio)
    self.c_proj = nn.Linear(width * expand_ratio, width)
    self.gelu = nn.GELU()
    init_linear(self.c_fc, init_scale)
    init_linear(self.c_proj, init_scale)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.c_proj(self.gelu(self.c_fc(x)))


class ResidualAttentionBlock(nn.Module):
  def __init__(self, *, width: int, heads: int, init_scale: float, qkv_bias: bool, qk_norm: bool):
    super().__init__()
    self.attn = MultiheadAttention(
      width=width,
      heads=heads,
      init_scale=init_scale,
      qkv_bias=qkv_bias,
      qk_norm=qk_norm,
    )
    self.ln_1 = nn.LayerNorm(width, elementwise_affine=True, eps=1e-6)
    self.mlp = MLP(width=width, init_scale=init_scale)
    self.ln_2 = nn.LayerNorm(width, elementwise_affine=True, eps=1e-6)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    x = x + self.attn(self.ln_1(x))
    return x + self.mlp(self.ln_2(x))


class Transformer(nn.Module):
  def __init__(
    self,
    *,
    width: int,
    layers: int,
    heads: int,
    init_scale: float,
    qkv_bias: bool,
    qk_norm: bool,
  ):
    super().__init__()
    self.width = width
    self.layers = layers
    self.resblocks = nn.ModuleList([
      ResidualAttentionBlock(
        width=width,
        heads=heads,
        init_scale=init_scale,
        qkv_bias=qkv_bias,
        qk_norm=qk_norm,
      )
      for _ in range(layers)
    ])

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    for block in self.resblocks:
      x = block(x)
    return x


class QKVMultiheadCrossAttention(nn.Module):
  def __init__(self, *, heads: int, width: int, qk_norm: bool):
    super().__init__()
    self.heads = heads
    head_dim = width // heads
    self.q_norm = nn.LayerNorm(head_dim, elementwise_affine=True, eps=1e-6) if qk_norm else nn.Identity()
    self.k_norm = nn.LayerNorm(head_dim, elementwise_affine=True, eps=1e-6) if qk_norm else nn.Identity()

  def forward(self, q: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
    batch_size, num_queries, width = q.shape
    num_data = kv.shape[1]
    head_dim = width // self.heads
    q = q.view(batch_size, num_queries, self.heads, head_dim)
    kv = kv.view(batch_size, num_data, self.heads, head_dim * 2)
    k, v = torch.split(kv, head_dim, dim=-1)
    output = scaled_dot_product_attention(self.q_norm(q), self.k_norm(k), v)
    return output.reshape(batch_size, num_queries, -1)


class MultiheadCrossAttention(nn.Module):
  def __init__(self, *, width: int, heads: int, init_scale: float, qkv_bias: bool, qk_norm: bool):
    super().__init__()
    self.width = width
    self.heads = heads
    self.data_width = width
    self.c_q = nn.Linear(width, width, bias=qkv_bias)
    self.c_kv = nn.Linear(width, width * 2, bias=qkv_bias)
    self.c_proj = nn.Linear(width, width)
    self.attention = QKVMultiheadCrossAttention(heads=heads, width=width, qk_norm=qk_norm)
    init_linear(self.c_q, init_scale)
    init_linear(self.c_kv, init_scale)
    init_linear(self.c_proj, init_scale)

  def forward(self, x: torch.Tensor, data: torch.Tensor) -> torch.Tensor:
    return self.c_proj(self.attention(self.c_q(x), self.c_kv(data)))


class ResidualCrossAttentionBlock(nn.Module):
  def __init__(self, *, width: int, heads: int, init_scale: float, qkv_bias: bool, qk_norm: bool):
    super().__init__()
    self.attn = MultiheadCrossAttention(
      width=width,
      heads=heads,
      init_scale=init_scale,
      qkv_bias=qkv_bias,
      qk_norm=qk_norm,
    )
    self.ln_1 = nn.LayerNorm(width, elementwise_affine=True, eps=1e-6)
    self.ln_2 = nn.LayerNorm(width, elementwise_affine=True, eps=1e-6)
    self.mlp = MLP(width=width, init_scale=init_scale)
    self.ln_3 = nn.LayerNorm(width, elementwise_affine=True, eps=1e-6)

  def forward(self, x: torch.Tensor, data: torch.Tensor) -> torch.Tensor:
    x = x + self.attn(self.ln_1(x), self.ln_2(data))
    return x + self.mlp(self.ln_3(x))


class PointCrossAttentionEncoder(nn.Module):
  def __init__(
    self,
    *,
    fourier_embedder: FourierEmbedder,
    num_latents: int,
    downsample_ratio: int,
    point_feats: int,
    width: int,
    heads: int,
    layers: int,
    init_scale: float,
    qkv_bias: bool,
    use_ln_post: bool,
    qk_norm: bool,
  ):
    super().__init__()
    self.num_latents = num_latents
    self.downsample_ratio = downsample_ratio
    self.point_feats = point_feats
    self.fourier_embedder = fourier_embedder
    self.input_proj = nn.Linear(fourier_embedder.out_dim + point_feats, width)
    self.cross_attn = ResidualCrossAttentionBlock(
      width=width,
      heads=heads,
      init_scale=init_scale,
      qkv_bias=qkv_bias,
      qk_norm=qk_norm,
    )
    self.self_attn = Transformer(
      width=width,
      layers=layers,
      heads=heads,
      init_scale=init_scale,
      qkv_bias=qkv_bias,
      qk_norm=qk_norm,
    )
    self.ln_post = nn.LayerNorm(width) if use_ln_post else None

  def sample_points_and_latents(
    self,
    points: torch.Tensor,
    feats: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    num_input_points = self.num_latents * self.downsample_ratio
    if points.shape[1] != num_input_points:
      raise ValueError(f'Expected {num_input_points} points, got {points.shape[1]}')

    indices = torch.randperm(points.shape[1], device=points.device)[:num_input_points]
    input_points = points[:, indices]
    input_feats = feats[:, indices]
    _, query_indices = sample_farthest_points(
      input_points.float(),
      K=self.num_latents,
      random_start_point=True,
    )
    gather_indices = query_indices.unsqueeze(-1).expand(-1, -1, input_points.shape[-1])
    query_points = torch.gather(input_points, dim=1, index=gather_indices)
    feat_indices = query_indices.unsqueeze(-1).expand(-1, -1, input_feats.shape[-1])
    query_feats = torch.gather(input_feats, dim=1, index=feat_indices)

    query = torch.cat([self.fourier_embedder(query_points), query_feats], dim=-1)
    data = torch.cat([self.fourier_embedder(input_points), input_feats], dim=-1)
    return query, data

  def forward(self, points: torch.Tensor, feats: torch.Tensor) -> torch.Tensor:
    query, data = self.sample_points_and_latents(points, feats)
    query = self.input_proj(query)
    data = self.input_proj(data)
    latents = self.cross_attn(query, data)
    latents = self.self_attn(latents)
    return self.ln_post(latents) if self.ln_post is not None else latents


class Hunyuan3DOmniPointEncoder(nn.Module):
  output_channels = 1024

  def __init__(
    self,
    checkpoint_path: str,
    num_points: int = 40960,
    num_tokens: int = 2048,
    downsample_ratio: int = 20,
  ):
    super().__init__()
    if num_points != num_tokens * downsample_ratio:
      raise ValueError(
        f'Expected num_points == num_tokens * downsample_ratio, got '
        f'{num_points} != {num_tokens} * {downsample_ratio}'
      )
    self.num_points = num_points
    self.num_tokens = num_tokens
    self.downsample_ratio = downsample_ratio
    self.fourier_embedder = FourierEmbedder(num_freqs=8, include_pi=False)
    init_scale = 0.25 * math.sqrt(1.0 / self.output_channels)
    self.encoder = PointCrossAttentionEncoder(
      fourier_embedder=self.fourier_embedder,
      num_latents=self.num_tokens,
      downsample_ratio=self.downsample_ratio,
      point_feats=4,
      width=self.output_channels,
      heads=16,
      layers=8,
      init_scale=init_scale,
      qkv_bias=False,
      use_ln_post=True,
      qk_norm=True,
    )
    self.load_encoder_weights(checkpoint_path)

  def load_encoder_weights(self, checkpoint_path: str) -> None:
    path = Path(checkpoint_path)
    if not path.is_file():
      raise FileNotFoundError(f'Hunyuan3D-Omni VAE checkpoint not found: {path}')
    state_dict = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    if any(key.startswith('sal.encoder.') for key in state_dict):
      encoder_state_dict = {
        key.removeprefix('sal.'): value
        for key, value in state_dict.items()
        if key.startswith('sal.encoder.')
      }
    elif any(key.startswith('encoder.') for key in state_dict):
      encoder_state_dict = state_dict
    else:
      raise ValueError(f'Unsupported point encoder checkpoint format: {path}')
    self.load_state_dict(encoder_state_dict, strict=True)

  def forward(self, condition: torch.Tensor) -> torch.Tensor:
    if condition.ndim != 3 or condition.shape[1:] != (self.num_points, 7):
      raise ValueError(f'Expected point condition [B, {self.num_points}, 7], got {tuple(condition.shape)}')
    dtype = self.encoder.input_proj.weight.dtype
    condition = condition.to(dtype=dtype)
    return self.encoder(condition[..., :3], condition[..., 3:])
