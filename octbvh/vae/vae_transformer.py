import copy
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import ocnn

from octbvh.octbvh import OctBVH, get_input_feature, init_octbvh
from octbvh.vae.bvh_head import (
    LinearHead, CausalMLPHead, FlowHead)
from octbvh.vae.modules import OctreeC2SUpsample, OctreeS2CDownsample, VAEBlocks
from octbvh.transformer.octformer import MLP
from octbvh.utils.octree_utils import (
    bin_to_dec, dec_to_bin, octree2split, split2octree)


class Encoder(nn.Module):
  """Octree VAE encoder with configurable stage blocks."""

  def __init__(self, config):
    super().__init__()
    self.vae_cfg = config.VAE
    self.nempty = config.nempty
    self.channels = self.vae_cfg.enc_channels
    self.resblk_nums = self.vae_cfg.enc_resblk_nums
    self.stage_num = len(self.channels)
    self.groups = self.vae_cfg.groups
    self.resample_mode = self.vae_cfg.resample_mode

    # local_points(3) + bbox(6) input conv for all stages
    self.input_conv_lb = nn.ModuleList([
        ocnn.modules.OctreeConvGnRelu(
            9, self.channels[i], self.groups, nempty=self.nempty)
        for i in range(self.stage_num)
    ])

    # tri_verts(9) input conv only at depth (stage 0)
    self.input_conv_tri = ocnn.modules.OctreeConvGnRelu(
        9, self.channels[0], self.groups, nempty=self.nempty)

    self.blocks = nn.ModuleList([
        VAEBlocks(config, self.channels[i], self.resblk_nums[i])
        for i in range(self.stage_num)
    ])

    if self.resample_mode == 'conv':
      self.downsample = nn.ModuleList([
          ocnn.modules.OctreeConvGnRelu(
              self.channels[i], self.channels[i+1], self.groups,
              kernel_size=[2], stride=2, nempty=self.nempty)
          for i in range(self.stage_num - 1)
      ])
    else:
      self.downsample = nn.ModuleList([
          OctreeS2CDownsample(
              self.channels[i], self.channels[i+1],
              nempty=self.nempty)
          for i in range(self.stage_num - 1)
      ])

  def forward(self, data: dict, octbvh: OctBVH, depth: int):
    output = {}
    x = None

    for i in range(self.stage_num):
      d = depth - i
      if d in data['bboxes']:
        bbox_input = torch.cat(
            [data['local_points'][d], data['bboxes'][d]], dim=1)
        x_lb = self.input_conv_lb[i](bbox_input, octbvh, d)
        x = x_lb if x is None else x + x_lb

      if d == octbvh.depth and d in data['tri_verts']:
        x_tri = self.input_conv_tri(data['tri_verts'][d], octbvh, d)
        x = x_tri if x is None else x + x_tri

      x = self.blocks[i](x, octbvh, d)
      output[d] = x

      if i < self.stage_num - 1:
        x = self.downsample[i](x, octbvh, d)

    return output


class Decoder(nn.Module):
  """Octree VAE decoder with split prediction."""

  def __init__(self, config):
    super().__init__()
    self.vae_cfg = config.VAE
    self.nempty = config.nempty
    self.channels = self.vae_cfg.dec_channels
    self.resblk_nums = self.vae_cfg.dec_resblk_nums
    self.stage_num = len(self.resblk_nums)
    self.groups = self.vae_cfg.groups
    self.resample_mode = self.vae_cfg.resample_mode
    self.depth = config.depth

    # split prediction: last stage has no d+1 to predict, so heads cover
    # stages [start_split, stage_num - 1). split_stage_nums is the head count.
    self.split_stage_nums = self.vae_cfg.split_stage_nums
    self.start_split = (self.stage_num - 1) - self.split_stage_nums

    if self.resample_mode == 'conv':
      self.upsample = nn.ModuleList([
          ocnn.modules.OctreeDeconvGnRelu(
              self.channels[i - 1], self.channels[i], self.groups,
              kernel_size=[2], stride=2, nempty=self.nempty)
          for i in range(1, self.stage_num)
      ])
    else:
      self.upsample = nn.ModuleList([
          OctreeC2SUpsample(
              self.channels[i - 1], self.channels[i],
              nempty=self.nempty)
          for i in range(1, self.stage_num)
      ])

    self.blocks = nn.ModuleList([
        VAEBlocks(config, self.channels[i], self.resblk_nums[i])
        for i in range(self.stage_num)
    ])

    self.predict = nn.ModuleList([
        MLP(self.channels[i], self.channels[i] * 4, 256)
        for i in range(self.start_split, self.stage_num - 1)
    ])

  def decode(self, code: Dict[int, torch.Tensor], octbvh: OctBVH,
             depth: int, update_octree: bool = False):
    features = {}
    logits = {}
    x = code[depth]

    for i in range(self.stage_num):
      d = depth + i

      if i > 0:
        x = self.upsample[i - 1](x, octbvh, d - 1)
        if d in code:
          skip = ocnn.nn.octree_align(
              code[d], octbvh, octbvh, d, nempty=self.nempty)
          x = x + skip

      x = self.blocks[i](x, octbvh, d)
      features[d] = x

      if self.start_split <= i < self.stage_num - 1:
        j = i - self.start_split
        logit = self.predict[j](x)
        logits[d] = logit
        if update_octree:
          # split = octree2split(octbvh, d)
          split = dec_to_bin(logit.argmax(dim=-1), step=2)
          octbvh = split2octree(octbvh, split, d)

    return features, logits

  def forward(self, code: Dict[int, torch.Tensor], depth: int,
              octbvh: OctBVH, update_octree: bool = False):
    return self.decode(code, octbvh, depth, update_octree)


class BVHGeometryHead(nn.Module):
  """Predicts BVH boxes/triangles from decoder features (no bboxes_type)."""

  def __init__(self, config):
    super().__init__()
    self.vae_cfg = config.VAE
    self.depth = config.depth
    self.nempty = config.nempty
    self.channels = self.vae_cfg.dec_channels
    self.stage_num = len(self.vae_cfg.dec_resblk_nums)
    self.start_bbox = self.stage_num - self.vae_cfg.bbox_stage_nums
    self.start_tri = self.stage_num - self.vae_cfg.tri_stage_nums
    self.bbox_head_type = self.vae_cfg.bbox_head_type
    self.tri_vert_head_type = self.vae_cfg.tri_vert_head_type
    self.bbox_quantize_depth = self.vae_cfg.bbox_quantize_depth
    self.tri_quantize_depth = self.vae_cfg.tri_quantize_depth

    self.pred_bbox = nn.ModuleList([
        self._build_head(self.channels[i], 6, coord_mode='boundary',
                         head_type=self.bbox_head_type,
                         quantize_depth=self.bbox_quantize_depth)
        for i in range(self.start_bbox, self.stage_num)
    ])
    self.pred_tri_vert = nn.ModuleList([
        self._build_head(self.channels[i], 9, coord_mode='center',
                         head_type=self.tri_vert_head_type,
                         quantize_depth=self.tri_quantize_depth)
        for i in range(self.start_tri, self.stage_num)
    ])

  def _build_head(self, in_channels: int, num_coords: int,
                  coord_mode: str = 'center', head_type: str = 'linear',
                  quantize_depth: int = None):
    if head_type == 'linear':
      return LinearHead(in_channels, num_coords)
    if head_type == 'causal_mlp':
      return CausalMLPHead(
          in_channels, num_coords, quantize_depth, coord_mode)
    if head_type == 'flow':
      return FlowHead(in_channels, num_coords)
    raise ValueError(f'Invalid head type: {head_type}')

  def _get_target_data(self, targets, depth: int, key: str):
    coords = targets[key][depth]
    # use children >= 0 as occupancy mask
    splits = (targets['octbvh'].children[depth] != -1).bool()
    if self.nempty:
      coords = ocnn.nn.octree_depad(coords, targets['octbvh'], depth)
      splits = ocnn.nn.octree_depad(splits, targets['octbvh'], depth)
    return coords, splits

  def _update_octbvh(self, octbvh: OctBVH, depth: int,
                     bbox_d: torch.Tensor, tri_vert_d: Optional[torch.Tensor]):
    if bbox_d is not None:
      bbox_min = torch.minimum(bbox_d[:, :3], bbox_d[:, 3:])
      bbox_max = torch.maximum(bbox_d[:, :3], bbox_d[:, 3:])
    else:
      bbox_min, bbox_max = None, None
    if tri_vert_d is not None:
      tri_vert_d = torch.clamp(tri_vert_d, -1.0, 1.0)
    octbvh.bvh_grow(depth, None, bbox_min, bbox_max, tri_vert_d)

  def forward(self, features: Dict[int, torch.Tensor], depth: int,
              octbvh: OctBVH, targets=None, is_training: bool = True):
    bboxes, tri_verts = {}, {}
    loss_dict = {}

    head_start = min(self.start_bbox, self.start_tri)
    for i in range(head_start, self.stage_num):
      d = depth + i
      if d not in features:
        continue

      x = features[d]
      bbox_d, tri_vert_d = None, None

      if i >= self.start_bbox:
        if is_training:
          bbox_target_d, bbox_splits_d = self._get_target_data(targets, d, 'bboxes')

        bbox_d, bbox_losses = self.pred_bbox[i - self.start_bbox](
            x, bbox_target_d if is_training else None,
            bbox_splits_d if is_training else None,
            f'bbox_{d}', is_training)
        loss_dict.update(bbox_losses)

        if self.nempty:
          bbox_d = ocnn.nn.octree_pad(bbox_d, octbvh, d)
        bboxes[d] = bbox_d

      if i >= self.start_tri:
        if is_training:
          tri_target_d, tri_splits_d = self._get_target_data(targets, d, 'tri_verts')

        tri_kwargs = {}
        if is_training:
          tri_kwargs['gt_octbvh'] = targets['octbvh']
          if d == self.depth and 'gt_edge_pairs' in targets:
            tri_kwargs['gt_edge_pairs'] = targets['gt_edge_pairs']
            tri_kwargs['face_to_node'] = targets['face_to_node']
        tri_vert_d, tri_losses = self.pred_tri_vert[i - self.start_tri](
            x, tri_target_d if is_training else None,
            tri_splits_d if is_training else None,
            f'tri_{d}', is_training, **tri_kwargs)
        loss_dict.update(tri_losses)

        if self.nempty:
          tri_vert_d = ocnn.nn.octree_pad(tri_vert_d, octbvh, d)
        tri_verts[d] = tri_vert_d

      if not is_training:
        self._update_octbvh(octbvh, d, bbox_d, tri_vert_d)

    return {
        'bboxes': bboxes,
        'tri_verts': tri_verts,
        'losses': loss_dict,
        'octbvh_out': octbvh
    }


class DiagonalGaussian(object):

  def __init__(self, parameters: torch.Tensor, norm: bool = True,
               noise_strength: float = 0.0):
    super().__init__()
    self.parameters = parameters
    self.noise_strength = noise_strength
    self.mean, self.logvar = torch.chunk(parameters, 2, dim=1)
    if norm:
      self.mean = F.layer_norm(self.mean, (self.mean.shape[1],))
    self.logvar = torch.clamp(self.logvar, -30.0, 20.0)
    self.std = torch.exp(0.5 * self.logvar)
    self.var = torch.exp(self.logvar)

  def sample(self):
    z = self.mean + self.std * torch.randn_like(self.mean)
    if self.noise_strength > 0:
      p = torch.distributions.Uniform(0, self.noise_strength)
      z = z + p.sample((z.shape[0], 1)).to(z.device) * torch.randn_like(z)
    return z

  def kl(self, other: Optional['DiagonalGaussian'] = None):
    if other is None:
      out = 0.5 * (torch.pow(self.mean, 2) + self.var - 1.0 - self.logvar)
    else:
      out = 0.5 * (
          torch.pow(self.mean - other.mean, 2) / other.var +
          self.var / other.var - 1.0 - self.logvar + other.logvar)
    return out


class BVHVAE(nn.Module):

  def __init__(self, config):
    super().__init__()
    self.vae_cfg = config.VAE
    self.full_depth = config.full_depth
    self.depth = config.depth
    self.code_depth = self.vae_cfg.code_depth
    self.bvh_depth = getattr(config, 'bvh_depth', None) or self.full_depth
    self.nempty = config.nempty
    self.noise_strength = self.vae_cfg.noise_strength

    self.enc_channels = self.vae_cfg.enc_channels
    self.dec_channels = self.vae_cfg.dec_channels
    self.embedding_channels = self.vae_cfg.embedding_channels
    self.quantizer_type = self.vae_cfg.quantizer_type

    self.encoder = Encoder(config)
    self.decoder = Decoder(config)
    self.geometry_head = BVHGeometryHead(config)

    if self.quantizer_type == 'Gaussian':
      pre_channels = self.embedding_channels * 2
    elif self.quantizer_type == 'None':
      pre_channels = self.embedding_channels

    self.pre_proj = nn.ModuleDict()
    self.post_proj = nn.ModuleDict()
    for d in range(self.bvh_depth, self.code_depth + 1):
      self.pre_proj[str(d)] = nn.Linear(
          self.enc_channels[self.depth - d], pre_channels, bias=True)
      self.post_proj[str(d)] = nn.Linear(
          self.embedding_channels,
          self.dec_channels[::-1][self.depth - d],
          bias=True)

  def get_posterior(self, code: Dict[int, torch.Tensor], d: int,
                    training: bool = True):
    if self.quantizer_type == 'Gaussian':
      posterior = DiagonalGaussian(
          self.pre_proj[str(d)](code[d]), norm=True,
          noise_strength=self.noise_strength)
      z = posterior.sample() if training else posterior.mean
      vae_loss = posterior.kl()
    elif self.quantizer_type == 'None':
      z = self.pre_proj[str(d)](code[d])
      vae_loss = torch.tensor(0.0, device=z.device)
    else:
      raise ValueError(f"Invalid quantizer type: {self.quantizer_type}")
    return z, vae_loss

  def extract_code(self, octbvh: OctBVH, batch, training: bool = True):
    data = get_input_feature(octbvh, batch, self.nempty, feature="LBT")
    code = self.encoder(data, octbvh, octbvh.depth)

    z_dict, vae_loss_dict = {}, {}
    for d in range(self.bvh_depth, self.code_depth + 1):
      z, vae_loss = self.get_posterior(code, d, training=training)
      z_dict[d] = z
      vae_loss_dict[d] = vae_loss.mean()

    return z_dict, vae_loss_dict

  def decode_code(self, z_dict: Dict[int, torch.Tensor], octbvh: OctBVH,
                  update_octree: bool = False):
    # Project posterior to decoder input space
    code = {}
    for d in z_dict.keys():
      code[d] = self.post_proj[str(d)](z_dict[d])
    return self.decoder(code, self.bvh_depth, octbvh, update_octree)

  def _split_loss(self, logits: Dict[int, torch.Tensor], octbvh: OctBVH):
    """256-class CE loss on packed 8-bit child-occupancy per nempty parent."""
    output = {}
    for d, logit in logits.items():
      gt_split = bin_to_dec(octree2split(octbvh, d), step=2).long()
      output[f'split_ce_loss_{d}'] = F.cross_entropy(logit, gt_split)
      output[f'split_accuracy_{d}'] = (logit.argmax(dim=-1) == gt_split).float().mean()
    return output

  def forward_model(self, batch, training: bool = True):
    octbvh_in = batch['octbvh']
    if training:
      octbvh_out = copy.deepcopy(octbvh_in)
    else:
      octbvh_out = init_octbvh(
          self.depth, self.full_depth, batch_size=octbvh_in.batch_size, 
          device=octbvh_in.device, mode=octbvh_in.mode, 
          bbox_quantize_depth=octbvh_in.bbox_quantize_depth,
          tri_quantize_depth=octbvh_in.tri_quantize_depth,
          bvh_depth=self.bvh_depth)
      for d in range(self.full_depth, self.code_depth + 1):
        split_d = (octbvh_in.children[d] >= 0).long()
        octbvh_out.bvh_grow(d, split_d, None, None, None)

    z, vae_loss = self.extract_code(octbvh_in, batch, training=training)
    features, logits = self.decode_code(
        z, octbvh_out, update_octree=(not training))
    output = self.geometry_head(
        features, self.bvh_depth, octbvh_out, batch if training else None, training)

    if training:
      output['losses']['vae_loss'] = torch.stack(list(vae_loss.values())).mean()
      output['losses'].update(self._split_loss(logits, octbvh_in))
    output['features'] = features

    return output

  def forward(self, batch):
    output = self.forward_model(batch, training=True)
    return output['losses']

  def generate(self, batch):
    output = self.forward_model(batch, training=False)
    return output['octbvh_out']

  @torch.no_grad()
  def decode_to_mesh(self, z: torch.Tensor, octbvh: OctBVH):
    """Decode a latent tensor at code_depth into a triangle-soup mesh.

    Args:
      z: latent feats at code_depth, sorted by shuffled xyz key.
      octbvh: OctBVH skeleton built from the latent coords.

    Returns:
      mesh: trimesh.Trimesh of the decoded triangles.
      triangle_soup: trimesh.Trimesh of disconnected decoder triangles
        (same as ``mesh`` for ``BVHVAE``).
      octbvh_out: OctBVH grown by geometry_head.
    """
    from octbvh.utils.inference import build_triangle_soup
    features, _ = self.decode_code(
        {self.code_depth: z}, octbvh, update_octree=True)
    out = self.geometry_head(
        features, self.bvh_depth, octbvh, targets=None, is_training=False)
    octbvh_out = out['octbvh_out']
    _, triangle_soup = build_triangle_soup(octbvh_out)
    return triangle_soup, triangle_soup, octbvh_out
