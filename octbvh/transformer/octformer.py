# --------------------------------------------------------
# OctFormer: Octree-based Transformers for 3D Point Clouds
# Copyright (c) 2023 Peng-Shuai Wang <wangps@hotmail.com>
# Licensed under The MIT License [see LICENSE for details]
# Written by Peng-Shuai Wang
# --------------------------------------------------------

import numpy as np
import torch
from torch.nn import LayerNorm, GELU
import torch.nn.functional as F
import ocnn
from ocnn.octree import Octree
import copy
from typing import Optional, List
from torch.utils.checkpoint import checkpoint
from torch.nn.attention import sdpa_kernel, SDPBackend
from .positional_embedding import RotaryPosEmb, SinPosEmb, AbsPosEmb, RMSNorm, LayerScale
from octbvh.utils.utils import resort_data, resort_inverse, octree2pos
from octbvh.octbvh import OctBVH

class OctreeT(Octree):

  def __init__(self, octree, config, nempty: bool = True, depth_list: List[int] = None):
    super().__init__(octree.depth, octree.full_depth)
    self.__dict__.update(octree.__dict__)

    self.config = config
    self.max_depth = config.max_depth
    self.patch_size = config.patch_size
    self.dilation = config.dilation    # TODO dilation as a list
    self.nempty = nempty
    self.depth_list = depth_list
    self.invalid_mask_value = -1e3
    self.use_tf_mask = getattr(config, 'use_tf_mask', True)
    self.block_num = self.patch_size * self.dilation

    self.build_t()

  def build_t(self):
    self.build_batch_idx()
    self.build_depth_idx()
    self.build_pos()
    # self.build_seqlens()
    self.build_sort_idx()

    patch_attn_mask, dilate_attn_mask = self.build_attn_mask()
    if self.use_tf_mask:
      patch_tf_mask, dilate_tf_mask = self.build_teacher_forcing_mask()
      self.patch_mask = {d: patch_attn_mask[d] + patch_tf_mask[d] for d in self.depth_list}
      self.dilate_mask = {d: dilate_attn_mask[d] + dilate_tf_mask[d] for d in self.depth_list}
    else:
      self.patch_mask = patch_attn_mask
      self.dilate_mask = dilate_attn_mask

  def build_batch_idx(self):
    raw = {d: self.batch_id(d, nempty=self.nempty) for d in self.depth_list}
    self.batch_idx = {d: torch.cat([raw[di] for di in self.depth_list if di <= d])
                      for d in self.depth_list}

  def build_depth_idx(self):
    nnum_leaf = self.nnum_nempty if self.nempty else self.nnum
    raw = {d: torch.ones(nnum_leaf[d], device=self.device).long() * d
            for d in self.depth_list}
    self.depth_idx = {d: torch.cat([raw[di] for di in self.depth_list if di <= d])
                      for d in self.depth_list}
  
  def build_pos(self):
    raw = octree2pos(self, self.depth_list, self.max_depth, self.nempty)
    self.pos = {d: torch.cat([raw[di] for di in self.depth_list if di <= d])
                for d in self.depth_list}

  def build_sort_idx(self):
    self.indices = {}
    for d in self.depth_list:
      global_idx = self.batch_idx[d] * 100 + self.depth_idx[d] * 10
      _, self.indices[d] = torch.sort(global_idx, stable=True)
      self.batch_idx[d] = self.batch_idx[d][self.indices[d]]
      self.depth_idx[d] = self.depth_idx[d][self.indices[d]].long()
      self.pos[d] = self.pos[d][self.indices[d]]

  def build_attn_mask(self):
    patch_mask = {}
    dilate_mask = {}
    for d in self.depth_list:
      batch = self.patch_partition(self.batch_idx[d], self.batch_size)
      mask = batch.view(-1, self.patch_size)
      patch_mask[d] = self._calc_attn_mask(mask)

      mask = batch.view(-1, self.patch_size, self.dilation)
      mask = mask.transpose(1, 2).reshape(-1, self.patch_size)
      dilate_mask[d] = self._calc_attn_mask(mask)
    return patch_mask, dilate_mask

  def build_teacher_forcing_mask(self):
    patch_tf_mask = {}
    dilate_tf_mask = {}
    for d in self.depth_list:
      group = self.patch_partition(self.depth_idx[d], fill_value=self.max_depth + 1)
      mask = group.view(-1, self.patch_size)
      patch_tf_mask[d] = self._calc_attn_mask(mask, cond="le")

      mask = group.view(-1, self.patch_size, self.dilation)
      mask = mask.transpose(1, 2).reshape(-1, self.patch_size)
      dilate_tf_mask[d] = self._calc_attn_mask(mask, cond="le")
    return patch_tf_mask, dilate_tf_mask

  def _calc_attn_mask(self, mask: torch.Tensor, cond="neq"):
    attn_mask = mask.unsqueeze(2) - mask.unsqueeze(1)
    if cond == "neq":
      # Standard mask: ensures tokens from different batches do not interact.
      mask_label = attn_mask != 0
    elif cond == "le":
      # Teacher-forcing/causal mask: a token can only attend to previous tokens.
      mask_label = attn_mask < 0
    else:
      raise ValueError("Invalid condition")
    attn_mask = torch.zeros_like(attn_mask).masked_fill(
        mask_label, self.invalid_mask_value)
    return attn_mask
  
  def build_seqlens(self):
    self.cu_seqlens = [0]
    self.max_seqlen = 0
    for i in range(self.batch_size):
      mask = self.batch_idx == i
      self.cu_seqlens.append(self.cu_seqlens[-1] + mask.sum().item())
      self.max_seqlen = max(self.max_seqlen, mask.sum().item())

    self.cu_seqlens = torch.tensor(self.cu_seqlens, device=self.device, dtype=torch.int)

  def patch_partition(self, data: torch.Tensor, fill_value=0.0):
    nnum_t = data.shape[0]
    nnum_a = int(np.ceil(nnum_t / self.block_num) * self.block_num)
    patch_data = torch.full((nnum_a,) + data.shape[1:], fill_value, device=self.device, dtype=data.dtype)
    patch_data[:nnum_t] = data
    return patch_data

  def patch_reverse(self, data: torch.Tensor, nnum_t):
    patch_reverse_data = data[:nnum_t]
    return patch_reverse_data


class MLP(torch.nn.Module):

  def __init__(self, in_features: int, hidden_features: Optional[int] = None,
               out_features: Optional[int] = None, activation=torch.nn.GELU,
               drop: float = 0.0, **kwargs):
    super().__init__()
    self.in_features = in_features
    self.out_features = out_features or in_features
    self.hidden_features = hidden_features or in_features

    self.fc1 = torch.nn.Linear(self.in_features, self.hidden_features)
    self.act = activation()
    self.fc2 = torch.nn.Linear(self.hidden_features, self.out_features)
    self.drop = torch.nn.Dropout(drop, inplace=True)

  def forward(self, data: torch.Tensor):
    data = self.fc1(data)
    data = self.act(data)
    data = self.drop(data)
    data = self.fc2(data)
    data = self.drop(data)
    return data


class OctreeAttention(torch.nn.Module):

  def __init__(self, config, block_idx):
    super().__init__()
    self.config = config
    self.dim = config.num_embed
    self.patch_size = config.patch_size
    self.num_heads = config.num_heads
    self.block_idx = block_idx
    self.dilation = 1 if (block_idx % 2) == 0 else config.dilation
    self.scale = getattr(
        config, "qk_scale", (self.dim // self.num_heads) ** -0.5)
    self.qkv_bias = getattr(config, "qkv_bias", True)
    self.drop_rate = config.drop_rate
    norm_layer = config.norm_layer

    self.q_proj = torch.nn.Linear(self.dim, self.dim, bias=self.qkv_bias)
    self.k_proj = torch.nn.Linear(self.dim, self.dim, bias=self.qkv_bias)
    self.v_proj = torch.nn.Linear(self.dim, self.dim, bias=self.qkv_bias)
    
    # QK Norm
    self.q_norm = eval(norm_layer)(self.dim // self.num_heads)
    self.k_norm = eval(norm_layer)(self.dim // self.num_heads)

    self.attn_drop = self.drop_rate
    self.proj = torch.nn.Linear(self.dim, self.dim)
    self.proj_drop = torch.nn.Dropout(self.drop_rate)
    self.proj_norm = eval(norm_layer)(self.dim)
    self.softmax = torch.nn.Softmax(dim=-1)
    self.rope = RotaryPosEmb(config, rope_mixed=True)

  def forward(self, data: torch.Tensor, octree: OctreeT, depth: int):
    H = self.num_heads
    K = self.patch_size
    C = self.dim
    D = self.dilation

    if D > 1:
      mask = octree.dilate_mask[depth]
    else:
      mask = octree.patch_mask[depth]
    mask = mask.float().unsqueeze(1)

    def patchify(x: torch.Tensor, H, K, C, D):
      # patch partition
      x = octree.patch_partition(x)
      if D > 1:    # dilation
        x = x.view(-1, K, D, C).transpose(1, 2).reshape(-1, C)
      x = x.reshape(-1, K, H, C // H).permute(0, 2, 1, 3)  # (N, H, K, C // H)
      return x

    q = self.q_proj(data)
    k = self.k_proj(data)
    v = self.v_proj(data)
    q = self.q_norm(q.reshape(-1, H, C // H)).reshape(-1, C)
    k = self.k_norm(k.reshape(-1, H, C // H)).reshape(-1, C)

    # apply rotary position embedding
    q, k = self.rope(q, k, octree.pos[depth])
    
    data_length = q.shape[0]
    q = patchify(q, H, K, C, D)
    k = patchify(k, H, K, C, D)
    v = patchify(v, H, K, C, D)
    
    data = F.scaled_dot_product_attention(
      q, k, v, attn_mask=mask,
      dropout_p=self.attn_drop if self.training else 0.0,
      scale=self.scale)

    data = data.transpose(1, 2).reshape(-1, C)

    # patch reverse
    if D > 1:    # dilation
      data = data.view(-1, D, K, C).transpose(1, 2).reshape(-1, C)

    # patch reverse
    data = octree.patch_reverse(data, data_length)

    # ffn
    data = self.proj(self.proj_norm(data))
    data = self.proj_drop(data)
    return data

  def extra_repr(self) -> str:
    return 'dim={}, patch_size={}, num_heads={}, dilation={}'.format(
        self.dim, self.patch_size, self.num_heads, self.dilation)    # noqa


class OctFormerBlock(torch.nn.Module):

  def __init__(self, config, block_idx):
    super().__init__()
    self.dim = config.num_embed
    self.num_heads = config.num_heads
    self.mlp_ratio = getattr(config, "mlp_ratio", 4.0)
    self.drop_rate = config.drop_rate
    self.pos_emb = config.pos_emb
    self.norm_layer = config.norm_layer
    self.activation = config.activation

    self.norm1 = eval(self.norm_layer)(self.dim)
    self.attention = OctreeAttention(config, block_idx)
    self.ls1 = LayerScale(self.dim, config.init_values) if config.get(
        "init_values") else torch.nn.Identity()
    self.norm2 = eval(self.norm_layer)(self.dim)
    self.mlp = MLP(self.dim, int(self.dim * self.mlp_ratio),
                   self.dim, eval(self.activation), self.drop_rate)
    self.ls2 = LayerScale(self.dim, config.init_values) if config.get(
        "init_values") else torch.nn.Identity()
    self.dropout = torch.nn.Dropout(self.drop_rate)
    self.pos_emb = eval(self.pos_emb)(config)
    self.use_ctx = config.get("condition_policy", None) == "cross_attn" and \
        (block_idx % config.context_interval == 0)
    if self.use_ctx:
      self.ctx_dim = config.context_dim
      self.cross_norm = eval(self.norm_layer)(self.dim)
      self.ctx_norm = eval(self.norm_layer)(self.ctx_dim)
      self.ls_ctx = LayerScale(self.dim, config.init_values) if config.get(
          "init_values") else torch.nn.Identity()
      self.cross_attn = torch.nn.MultiheadAttention(
          embed_dim=self.dim, num_heads=self.num_heads, dropout=self.drop_rate,
          kdim=self.ctx_dim, vdim=self.ctx_dim, batch_first=True)

  def forward(self, data: torch.Tensor, octree: OctreeT, context: torch.Tensor,
              depth: int = None):
    pe = self.pos_emb(octree.depth_idx[depth], octree.pos[depth])
    data = pe + data
    attn_output = self.attention(self.norm1(data), octree, depth)
    data = data + self.dropout(self.ls1(attn_output))
    if self.use_ctx:
      cross_attn = self.cross_norm(data)
      context = self.ctx_norm(context)
      cross_attn_list = []
      for i in range(octree.batch_size):
        cross_attn_i = cross_attn[octree.cu_seqlens[i]:octree.cu_seqlens[i+1]]
        cross_attn_i, _ = self.cross_attn(
            query=cross_attn_i.unsqueeze(0), key=context[i:i+1], value=context[i:i+1])
        cross_attn_list.append(cross_attn_i[0])
      cross_attn = torch.cat(cross_attn_list, dim=0)
      data = data + self.ls_ctx(cross_attn)
    ffn = self.mlp(self.norm2(data))
    data = data + self.dropout(self.ls2(ffn))
    return data


class OctFormerStage(torch.nn.Module):

  def __init__(self, config, *kwargs):
    super().__init__()
    self.num_blocks = config.num_blocks
    self.use_checkpoint = config.use_checkpoint

    self.blocks = torch.nn.ModuleList(
        [OctFormerBlock(config, block_idx=i) for i in range(self.num_blocks)])

  def forward(self, data: torch.Tensor, octree: OctreeT, context: torch.Tensor,
              depth: int = None):
    data = resort_data(data, octree.indices[depth])
    for i in range(self.num_blocks):
      if self.use_checkpoint and self.training:
        data = checkpoint(self.blocks[i], data, octree, context,
                          depth, use_reentrant=False)
      else:
        data = self.blocks[i](data, octree, context, depth)
    data = resort_inverse(data, octree.indices[depth])
    return data

  @classmethod
  def build_config(cls, cfg, num_embed: int = None, num_blocks: int = None):
    new_cfg = copy.deepcopy(cfg)
    new_cfg.defrost()
    if num_embed is not None:
      assert num_embed % cfg.num_heads == 0, "num_embed must be divisible by num_heads"
      new_cfg.num_embed = num_embed
    if num_blocks is not None:
      new_cfg.num_blocks = num_blocks
    new_cfg.freeze()
    return new_cfg

class OctFormer(torch.nn.Module):

  def __init__(self, config, num_blocks):
    super().__init__()
    self.config = config
    stage_config = OctFormerStage.build_config(config, num_blocks=num_blocks)
    self.layers = OctFormerStage(stage_config, num_blocks)

  def forward(self, data: torch.Tensor, octree: Octree, depth_list: List[int],
              context: torch.Tensor = None, depth: int = None):

    octreeT = OctreeT(octree, config=self.config, depth_list=depth_list)
    data = self.layers(data, octreeT, context, depth)
    return data