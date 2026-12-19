import torch
import torch.nn.functional as F
import ocnn
from torch.utils.checkpoint import checkpoint
from octbvh.transformer.octformer import OctFormerStage, OctreeT
from octbvh.octbvh import OctBVH


def zero_module(module: torch.nn.Module) -> torch.nn.Module:
  """Zero out the parameters of a module and return it."""
  for p in module.parameters():
    p.detach().zero_()
  return module


class _OctreeSpatialResampleBase(torch.nn.Module):

  def __init__(self, nempty: bool = True):
    super().__init__()
    self.nempty = nempty

  def _pad(self, x: torch.Tensor, octbvh: OctBVH, depth: int):
    return ocnn.nn.octree_pad(x, octbvh, depth) if self.nempty else x

  def _depad(self, x: torch.Tensor, octbvh: OctBVH, depth: int):
    return ocnn.nn.octree_depad(x, octbvh, depth) if self.nempty else x

  def _space_to_channel(self, x: torch.Tensor, octbvh: OctBVH, depth: int):
    if x.shape[0] != octbvh.nnum[depth]:
      raise ValueError(f'Expected {octbvh.nnum[depth]} nodes at depth {depth}, got {x.shape[0]}')

    valid_parent = octbvh.children[depth - 1] != -1
    channels = x.shape[1]
    out = x.new_zeros(valid_parent.shape[0], channels * 8)
    out[valid_parent] = x.reshape(-1, channels * 8)
    return out

  def _channel_to_space(self, x: torch.Tensor, octbvh: OctBVH, depth: int):
    if x.shape[0] != octbvh.nnum[depth]:
      raise ValueError(f'Expected {octbvh.nnum[depth]} nodes at depth {depth}, got {x.shape[0]}')
    if x.shape[1] % 8 != 0:
      raise ValueError(f'Input channels must be divisible by 8, got {x.shape[1]}')

    child_keys = octbvh.keys[depth + 1]
    channels = x.shape[1] // 8
    if child_keys.numel() == 0:
      return x.new_zeros(0, channels)

    parent_mask = octbvh.children[depth] >= 0

    out = x[parent_mask].reshape(-1, channels)
    return out

  def _channel_average(self, x: torch.Tensor, out_channels: int):
    if x.shape[1] % out_channels != 0:
      raise ValueError(
          f'Cannot average {x.shape[1]} channels into {out_channels} channels')
    return x.reshape(x.shape[0], out_channels, x.shape[1] // out_channels).mean(dim=-1)

  def _channel_duplicate(self, x: torch.Tensor, out_channels: int):
    if out_channels % x.shape[1] != 0:
      raise ValueError(
          f'Cannot duplicate {x.shape[1]} channels into {out_channels} channels')
    repeat = out_channels // x.shape[1]
    return x.repeat_interleave(repeat, dim=1)


class OctreeS2CDownsample(_OctreeSpatialResampleBase):
  """Downsamples octree features by folding child nodes into parent channels."""

  def __init__(self, in_channels: int, out_channels: int,
               nempty: bool = True):
    super().__init__(nempty=nempty)
    if out_channels % 8 != 0:
      raise ValueError(f'`out_channels` must be divisible by 8, got {out_channels}')
    if (in_channels * 8) % out_channels != 0:
      raise ValueError(
          f'`in_channels * 8` must be divisible by `out_channels`, got '
          f'{in_channels} and {out_channels}')

    self.out_channels = out_channels
    self.norm1 = torch.nn.LayerNorm(in_channels, elementwise_affine=True, eps=1e-6)
    self.norm2 = torch.nn.LayerNorm(out_channels, elementwise_affine=False, eps=1e-6)
    self.conv1 = ocnn.nn.OctreeConv(
        in_channels, out_channels // 8, kernel_size=[3], stride=1, nempty=nempty)
    self.conv2 = zero_module(ocnn.nn.OctreeConv(
        out_channels, out_channels, kernel_size=[3], stride=1, nempty=nempty))

  def forward(self, x: torch.Tensor, octbvh: OctBVH, depth: int):
    h = self.norm1(x)
    h = F.silu(h)
    h = self.conv1(h, octbvh, depth)
    h = self._pad(h, octbvh, depth)
    h = self._space_to_channel(h, octbvh, depth)
    h = self._depad(h, octbvh, depth - 1)
    h = self.norm2(h)
    h = F.silu(h)
    h = self.conv2(h, octbvh, depth - 1)

    # Skip connection: spatial2channel + channel average
    skip = self._pad(x, octbvh, depth)
    skip = self._space_to_channel(skip, octbvh, depth)
    skip = self._channel_average(skip, self.out_channels)
    skip = self._depad(skip, octbvh, depth - 1)
    return h + skip


class OctreeC2SUpsample(_OctreeSpatialResampleBase):
  """Upsamples octree features by unfolding parent channels into child nodes."""

  def __init__(self, in_channels: int, out_channels: int,
               nempty: bool = True):
    super().__init__(nempty=nempty)
    if in_channels % 8 != 0:
      raise ValueError(f'`in_channels` must be divisible by 8, got {in_channels}')
    if out_channels % (in_channels // 8) != 0:
      raise ValueError(
          f'`out_channels` must be divisible by `in_channels // 8`, got '
          f'{out_channels} and {in_channels}')

    self.out_channels = out_channels
    self.norm1 = torch.nn.LayerNorm(in_channels, elementwise_affine=True, eps=1e-6)
    self.norm2 = torch.nn.LayerNorm(out_channels, elementwise_affine=False, eps=1e-6)
    self.conv1 = ocnn.nn.OctreeConv(
        in_channels, out_channels * 8, kernel_size=[3], stride=1, nempty=nempty)
    self.conv2 = zero_module(ocnn.nn.OctreeConv(
        out_channels, out_channels, kernel_size=[3], stride=1, nempty=nempty))

  def forward(self, x: torch.Tensor, octbvh: OctBVH, depth: int):
    h = self.norm1(x)
    h = F.silu(h)
    h = self.conv1(h, octbvh, depth)
    h = self._pad(h, octbvh, depth)
    h = self._channel_to_space(h, octbvh, depth)
    h = self._depad(h, octbvh, depth + 1)
    h = self.norm2(h)
    h = F.silu(h)
    h = self.conv2(h, octbvh, depth + 1)

    # Skip connection: channel2spatial + channel duplicate
    skip = self._pad(x, octbvh, depth)
    skip = self._channel_to_space(skip, octbvh, depth)
    skip = self._channel_duplicate(skip, self.out_channels)
    skip = self._depad(skip, octbvh, depth + 1)
    return h + skip


class OCNNBlock(torch.nn.Module):
  """An OCNN block with conv -> norm -> MLP -> residual add."""

  def __init__(self, channels: int, nempty: bool = True,
               mlp_ratio: float = 4.0):
    super().__init__()
    self.norm = torch.nn.LayerNorm(channels, elementwise_affine=True, eps=1e-6)
    self.conv = ocnn.nn.OctreeConv(
        channels, channels, kernel_size=[3], stride=1, nempty=nempty)
    self.mlp = torch.nn.Sequential(
        torch.nn.Linear(channels, int(channels * mlp_ratio)),
        torch.nn.SiLU(),
        zero_module(torch.nn.Linear(int(channels * mlp_ratio), channels)),
    )

  def forward(self, data: torch.Tensor, octbvh: OctBVH, depth: int):
    h = self.conv(data, octbvh, depth)
    h = self.norm(h)
    h = self.mlp(h)
    return data + h


class VAEBlocks(torch.nn.Module):
  """A stage block that switches between OctFormer and OCNN blocks."""

  def __init__(self, config, channels: int, num_blocks: int):
    super().__init__()
    self.block_type = config.VAE.block_type
    self.transformer_cfg = config.OctFormer
    self.nempty = config.nempty
    self.use_checkpoint = getattr(config.VAE, 'use_checkpoint', True)

    if self.block_type == 'octformer':
      cfg_i = OctFormerStage.build_config(
          self.transformer_cfg, num_embed=channels, num_blocks=num_blocks)
      self.block = OctFormerStage(cfg_i)
    elif self.block_type == 'ocnn':
      self.block = torch.nn.ModuleList([
          OCNNBlock(channels, nempty=self.nempty)
          for _ in range(num_blocks)
      ])

  def forward(self, data: torch.Tensor, octbvh: OctBVH, depth: int):
    if self.block_type == 'octformer':
      octree_t = OctreeT(
          octbvh, self.transformer_cfg, nempty=self.nempty, depth_list=[depth])
      data = self.block(data, octree_t, None, depth=depth)
    elif self.block_type == 'ocnn':
      for block in self.block:
        if self.use_checkpoint and self.training:
          data = checkpoint(block, data, octbvh, depth, use_reentrant=False)
        else:
          data = block(data, octbvh, depth)

    return data
