"""Uni3D point-cloud encoder.

Adapted from BAAI's Uni3D implementation (``models/point_encoder.py``) and
modified to use PyTorch3D farthest-point sampling instead of ``pointnet2_ops``,
which requires a CUDA build that is not available here. The module hierarchy
follows the upstream implementation so the official ``point_encoder.*`` weights
load without conversion. Training-only pieces (patch dropout) are dropped since
this module is used for evaluation only. See ``NOTICE.md`` for attribution.
"""

import torch
import torch.nn as nn

from ..pointops import farthest_point_centers, flat_neighbor_indices


class Group(nn.Module):
  """Partition a point cloud into ``num_group`` local neighbourhoods."""

  def __init__(self, num_group: int, group_size: int):
    super().__init__()
    self.num_group = num_group
    self.group_size = group_size

  def forward(
      self,
      xyz: torch.Tensor,
      color: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Group points around farthest-point-sampled centers.

    Args:
      xyz: Point positions, shape (B, N, 3).
      color: Per-point colors, shape (B, N, 3).

    Returns:
      Tuple of center-relative neighbourhoods (B, G, M, 3), centers (B, G, 3),
      and concatenated position/color features (B, G, M, 6).
    """
    batch_size, num_points, _ = xyz.shape
    center = farthest_point_centers(xyz, self.num_group)
    idx = flat_neighbor_indices(xyz, center, self.group_size)

    neighborhood = xyz.reshape(batch_size * num_points, -1)[idx, :]
    neighborhood = neighborhood.view(batch_size, self.num_group, self.group_size, 3).contiguous()

    neighborhood_color = color.reshape(batch_size * num_points, -1)[idx, :]
    neighborhood_color = neighborhood_color.view(
        batch_size, self.num_group, self.group_size, 3).contiguous()

    neighborhood = neighborhood - center.unsqueeze(2)
    features = torch.cat((neighborhood, neighborhood_color), dim=-1)
    return neighborhood, center, features


class Encoder(nn.Module):
  """Mini-PointNet that embeds each local neighbourhood into a token."""

  def __init__(self, encoder_channel: int):
    super().__init__()
    self.encoder_channel = encoder_channel
    self.first_conv = nn.Sequential(
        nn.Conv1d(6, 128, 1),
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
    """Embed neighbourhoods (B, G, M, 6) into group tokens (B, G, C)."""
    bs, g, n, _ = point_groups.shape
    point_groups = point_groups.reshape(bs * g, n, 6)
    feature = self.first_conv(point_groups.transpose(2, 1))
    feature_global = torch.max(feature, dim=2, keepdim=True)[0]
    feature = torch.cat([feature_global.expand(-1, -1, n), feature], dim=1)
    feature = self.second_conv(feature)
    feature_global = torch.max(feature, dim=2, keepdim=False)[0]
    return feature_global.reshape(bs, g, self.encoder_channel)


class PointcloudEncoder(nn.Module):
  """Tokenize a point cloud and run it through a timm vision transformer trunk."""

  def __init__(
      self,
      point_transformer: nn.Module,
      trans_dim: int,
      embed_dim: int,
      group_size: int,
      num_group: int,
      encoder_dim: int):
    super().__init__()
    self.trans_dim = trans_dim
    self.embed_dim = embed_dim
    self.group_size = group_size
    self.num_group = num_group
    self.encoder_dim = encoder_dim

    self.group_divider = Group(num_group=self.num_group, group_size=self.group_size)
    self.encoder = Encoder(encoder_channel=self.encoder_dim)
    self.encoder2trans = nn.Linear(self.encoder_dim, self.trans_dim)
    self.trans2embed = nn.Linear(self.trans_dim, self.embed_dim)
    self.cls_token = nn.Parameter(torch.zeros(1, 1, self.trans_dim))
    self.cls_pos = nn.Parameter(torch.randn(1, 1, self.trans_dim))
    self.pos_embed = nn.Sequential(
        nn.Linear(3, 128),
        nn.GELU(),
        nn.Linear(128, self.trans_dim),
    )
    # Upstream instantiates PatchDropout here; it is a no-op at inference and is
    # omitted so the evaluation path carries no training-only augmentation.
    self.patch_dropout = nn.Identity()
    self.visual = point_transformer

  def forward(self, pts: torch.Tensor, colors: torch.Tensor) -> torch.Tensor:
    """Encode a colored point cloud into a CLIP-aligned embedding (B, embed_dim)."""
    _, center, features = self.group_divider(pts, colors)

    group_input_tokens = self.encoder(features)
    group_input_tokens = self.encoder2trans(group_input_tokens)

    cls_tokens = self.cls_token.expand(group_input_tokens.size(0), -1, -1)
    cls_pos = self.cls_pos.expand(group_input_tokens.size(0), -1, -1)
    pos = self.pos_embed(center)

    x = torch.cat((cls_tokens, group_input_tokens), dim=1)
    pos = torch.cat((cls_pos, pos), dim=1)
    x = x + pos
    x = self.patch_dropout(x)
    x = self.visual.pos_drop(x)

    for blk in self.visual.blocks:
      x = blk(x)
    x = self.visual.norm(x[:, 0, :])
    x = self.visual.fc_norm(x)
    return self.trans2embed(x)
