"""ULIP-2 colored PointBERT encoder.

Adapted from Salesforce's ULIP implementation (``models/pointbert/point_encoder.py``
and ``models/pointbert/dvae.py``), trimmed to the inference path. Farthest-point
sampling comes from PyTorch3D instead of ``pointnet2_ops``, which requires a CUDA
build that is not available here. The module hierarchy follows the upstream
implementation so the official ``point_encoder.*`` weights load without
conversion. See ``NOTICE.md`` for attribution.
"""

import torch
import torch.nn as nn

from ..pointops import farthest_point_centers, flat_neighbor_indices


class Mlp(nn.Module):
  """Transformer feed-forward block."""

  def __init__(
      self,
      in_features: int,
      hidden_features: int | None = None,
      out_features: int | None = None,
      act_layer: type[nn.Module] = nn.GELU):
    super().__init__()
    out_features = out_features or in_features
    hidden_features = hidden_features or in_features
    self.fc1 = nn.Linear(in_features, hidden_features)
    self.act = act_layer()
    self.fc2 = nn.Linear(hidden_features, out_features)
    self.drop = nn.Identity()

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.fc2(self.act(self.fc1(x)))


class Attention(nn.Module):
  """Multi-head self-attention."""

  def __init__(self, dim: int, num_heads: int = 8, qkv_bias: bool = False):
    super().__init__()
    self.num_heads = num_heads
    head_dim = dim // num_heads
    self.scale = head_dim**-0.5
    self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
    self.proj = nn.Linear(dim, dim)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    b, n, c = x.shape
    qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, c // self.num_heads)
    qkv = qkv.permute(2, 0, 3, 1, 4)
    q, k, v = qkv[0], qkv[1], qkv[2]

    attn = (q @ k.transpose(-2, -1)) * self.scale
    attn = attn.softmax(dim=-1)

    x = (attn @ v).transpose(1, 2).reshape(b, n, c)
    return self.proj(x)


class Block(nn.Module):
  """Pre-norm transformer block. Stochastic depth is identity at inference."""

  def __init__(
      self,
      dim: int,
      num_heads: int,
      mlp_ratio: float = 4.0,
      qkv_bias: bool = False,
      norm_layer: type[nn.Module] = nn.LayerNorm):
    super().__init__()
    self.norm1 = norm_layer(dim)
    self.drop_path = nn.Identity()
    self.norm2 = norm_layer(dim)
    self.mlp = Mlp(in_features=dim, hidden_features=int(dim * mlp_ratio))
    self.attn = Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    x = x + self.drop_path(self.attn(self.norm1(x)))
    return x + self.drop_path(self.mlp(self.norm2(x)))


class TransformerEncoder(nn.Module):
  """Flat transformer encoder that re-injects the positional embedding per block."""

  def __init__(self, embed_dim: int, depth: int, num_heads: int):
    super().__init__()
    self.blocks = nn.ModuleList([
        Block(dim=embed_dim, num_heads=num_heads) for _ in range(depth)
    ])

  def forward(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    for block in self.blocks:
      x = block(x + pos)
    return x


class Group(nn.Module):
  """Partition a colored point cloud into ``num_group`` local neighbourhoods."""

  def __init__(self, num_group: int, group_size: int):
    super().__init__()
    self.num_group = num_group
    self.group_size = group_size

  def forward(self, points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Group a (B, N, 6) colored point cloud.

    Returns center-relative neighbourhoods with color appended, shape
    (B, G, group_size, 6), and the centers, shape (B, G, 3).
    """
    batch_size, num_points, channels = points.shape
    xyz = points[:, :, :3].contiguous()
    rgb = points[:, :, 3:] if channels > 3 else None

    center = farthest_point_centers(xyz, self.num_group)
    idx = flat_neighbor_indices(xyz, center, self.group_size)

    neighborhood = xyz.reshape(batch_size * num_points, -1)[idx, :]
    neighborhood = neighborhood.view(batch_size, self.num_group, self.group_size, 3).contiguous()
    neighborhood = neighborhood - center.unsqueeze(2)

    if rgb is not None:
      neighborhood_rgb = rgb.reshape(batch_size * num_points, -1)[idx, :]
      neighborhood_rgb = neighborhood_rgb.view(
          batch_size, self.num_group, self.group_size, -1).contiguous()
      neighborhood = torch.cat((neighborhood, neighborhood_rgb), dim=-1)

    return neighborhood, center


class Encoder(nn.Module):
  """Mini-PointNet that embeds each local neighbourhood into a token."""

  def __init__(self, encoder_channel: int, input_dim: int = 3):
    super().__init__()
    self.encoder_channel = encoder_channel
    self.first_conv = nn.Sequential(
        nn.Conv1d(input_dim, 128, 1),
        nn.BatchNorm1d(128),
        nn.ReLU(inplace=True),
        nn.Conv1d(128, 256, 1),
    )
    self.second_conv = nn.Sequential(
        nn.Conv1d(512, 512, 1),
        nn.BatchNorm1d(512),
        nn.ReLU(inplace=True),
        nn.Conv1d(512, self.encoder_channel, 1),
    )

  def forward(self, point_groups: torch.Tensor) -> torch.Tensor:
    """Embed neighbourhoods (B, G, M, C) into group tokens (B, G, encoder_channel)."""
    bs, g, n, c = point_groups.shape
    point_groups = point_groups.reshape(bs * g, n, c)
    feature = self.first_conv(point_groups.transpose(2, 1))
    feature_global = torch.max(feature, dim=2, keepdim=True)[0]
    feature = torch.cat([feature_global.expand(-1, -1, n), feature], dim=1)
    feature = self.second_conv(feature)
    feature_global = torch.max(feature, dim=2, keepdim=False)[0]
    return feature_global.reshape(bs, g, self.encoder_channel)


class PointTransformerColored(nn.Module):
  """PointBERT trunk used by ULIP-2 for 10k xyzrgb point clouds.

  Upstream name is ``PointTransformer_Colored``; renamed for house style. The
  submodule names are unchanged so checkpoints load as-is.
  """

  def __init__(
      self,
      trans_dim: int,
      depth: int,
      num_heads: int,
      group_size: int,
      num_group: int,
      encoder_dims: int):
    super().__init__()
    self.trans_dim = trans_dim
    self.group_size = group_size
    self.num_group = num_group
    self.encoder_dims = encoder_dims

    self.group_divider = Group(num_group=num_group, group_size=group_size)
    self.encoder = Encoder(encoder_channel=encoder_dims, input_dim=6)
    self.reduce_dim = nn.Linear(encoder_dims, trans_dim)

    self.cls_token = nn.Parameter(torch.zeros(1, 1, trans_dim))
    self.cls_pos = nn.Parameter(torch.randn(1, 1, trans_dim))
    self.pos_embed = nn.Sequential(
        nn.Linear(3, 128),
        nn.GELU(),
        nn.Linear(128, trans_dim),
    )
    self.blocks = TransformerEncoder(
        embed_dim=trans_dim, depth=depth, num_heads=num_heads)
    self.norm = nn.LayerNorm(trans_dim)

  def forward(self, points: torch.Tensor) -> torch.Tensor:
    """Encode a (B, N, 6) colored point cloud into (B, 2 * trans_dim) features."""
    neighborhood, center = self.group_divider(points)

    group_input_tokens = self.encoder(neighborhood)
    group_input_tokens = self.reduce_dim(group_input_tokens)

    cls_tokens = self.cls_token.expand(group_input_tokens.size(0), -1, -1)
    cls_pos = self.cls_pos.expand(group_input_tokens.size(0), -1, -1)
    pos = self.pos_embed(center)

    x = torch.cat((cls_tokens, group_input_tokens), dim=1)
    pos = torch.cat((cls_pos, pos), dim=1)
    x = self.blocks(x, pos)
    x = self.norm(x)
    return torch.cat([x[:, 0], x[:, 1:].max(1)[0]], dim=-1)
