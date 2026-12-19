import torch
import torch.nn as nn
import torch.nn.functional as F
import ocnn

from octbvh.octbvh import OctBVH, get_input_feature
from octbvh.transformer.octformer import OctFormerStage, OctreeT, MLP
from octbvh.utils import edge_utils


class MatchingHead(nn.Module):
  """Base for heads scoring an edge pair from its squared embedding difference.

  ``forward`` returns a logit (higher ⇒ more likely to be the same mesh edge),
  which is what the BCE objective consumes. ``cost`` converts that logit into the
  lower-is-better convention the candidate matchers expect, so a threshold on the
  cost is a threshold on ``1 - P(match)``.

  Subclasses must be invariant to exchanging the two per-vertex channel blocks of
  ``squared_diff``. Swapping the roles of the two edges of a pair leaves the
  ``same`` orientation untouched but exchanges those blocks in the ``flip``
  orientation, so a head without this invariance would score ``(a, b)`` and
  ``(b, a)`` differently and could pick opposite endpoint correspondences for
  what is the same candidate.
  """

  def cost(self, squared_diff: torch.Tensor) -> torch.Tensor:
    return 1.0 - torch.sigmoid(self(squared_diff))


class EdgeMatchingHead(MatchingHead):
  """Predicts a matching logit with an MLP over the squared embedding distance.

  The two per-vertex blocks are reduced to their elementwise sum and absolute
  difference before the MLP. That pair determines the unordered multiset of the
  two blocks, so no information is lost, while making the head symmetric in the
  two edges of a candidate by construction rather than by training convention.
  """

  def __init__(self, embed_channels: int):
    super().__init__()
    # Input: symmetric reduction of 2 vertex blocks = 2 * embed_channels
    self.mlp = MLP(embed_channels * 2, 4 * embed_channels, 1)

  def forward(self, squared_diff: torch.Tensor) -> torch.Tensor:
    """
    Args:
      squared_diff: (P, 2*C) squared differences [(v0_i-v0_j)^2, (v1_i-v1_j)^2]

    Returns:
      logits: (P,) matching logits
    """
    first, second = squared_diff.chunk(2, dim=-1)
    symmetric = torch.cat([first + second, (first - second).abs()], dim=-1)
    return self.mlp(symmetric).squeeze(-1)


class SpacetimeMatchingHead(MatchingHead):
  """Scores a pair with an explicit Lorentzian ``|Δs|² - |Δt|²`` metric.

  The vertex embedding is split in half into a space and a time part. The
  resulting metric is not positive definite, so unlike plain L2 it can represent
  the non-transitive connectivity of mesh edges: two corners may each be close
  to a third one without being close to each other. Only a global scale and
  offset are learned, which turns the metric itself into the decision boundary
  instead of hiding it inside an MLP. Summing over both vertex blocks makes the
  head symmetric in the two edges of a candidate.
  """

  def __init__(self, embed_channels: int):
    super().__init__()
    assert embed_channels % 2 == 0, 'spacetime head needs an even channel count'
    self.space_channels = embed_channels // 2
    self.log_scale = nn.Parameter(torch.zeros(1))
    self.bias = nn.Parameter(torch.zeros(1))

  def forward(self, squared_diff: torch.Tensor) -> torch.Tensor:
    """
    Args:
      squared_diff: (P, 2*C) squared differences [(v0_i-v0_j)^2, (v1_i-v1_j)^2]

    Returns:
      logits: (P,) matching logits
    """
    per_vertex = squared_diff.reshape(squared_diff.shape[0], 2, -1)
    space = per_vertex[:, :, :self.space_channels].sum(dim=(1, 2))
    time = per_vertex[:, :, self.space_channels:].sum(dim=(1, 2))
    return self.bias - self.log_scale.exp() * (space - time)


def build_matching_head(name: str, embed_channels: int) -> MatchingHead:
  if name == 'spacetime':
    return SpacetimeMatchingHead(embed_channels)
  if name == 'mlp':
    return EdgeMatchingHead(embed_channels)
  raise ValueError(f'Unknown matching head: {name}')


class OctEdgeBVHUNet(nn.Module):
  """OctFormer-based UNet on OctBVH that produces per-face features.

  Takes the OctBVH bbox(9ch) + tri_verts(9ch) inputs (see
  :func:`octbvh.octbvh.get_input_feature`) and returns node features at the
  finest depth.
  """

  def __init__(self, config):
    super().__init__()
    unet_cfg = config.UNet
    octformer_cfg = config.OctFormer
    self.depth = config.depth
    self.nempty = config.get('nempty', False)

    enc_channels = unet_cfg.enc_channels
    dec_channels = unet_cfg.dec_channels
    enc_resblk_nums = unet_cfg.enc_resblk_nums
    dec_resblk_nums = unet_cfg.dec_resblk_nums
    out_channels = unet_cfg.out_channels
    groups = unet_cfg.groups

    self.encoder_stages = len(enc_channels) - 1
    self.decoder_stages = len(dec_channels) - 1
    assert self.encoder_stages == self.decoder_stages

    # Two input convs: bbox (9ch, all depths) and tri_verts (9ch, finest only).
    self.input_conv = ocnn.modules.OctreeConvGnRelu(
        13, enc_channels[0], groups, nempty=self.nempty)

    self.enc_blocks = nn.ModuleList()
    self.enc_blocks.append(self._build_stage(
        octformer_cfg, enc_channels[0], enc_resblk_nums[0]))
    self.downsample = nn.ModuleList()
    for i in range(self.encoder_stages):
      self.downsample.append(ocnn.modules.OctreeConvGnRelu(
          enc_channels[i], enc_channels[i + 1], groups,
          kernel_size=[2], stride=2, nempty=self.nempty))
      self.enc_blocks.append(self._build_stage(
          octformer_cfg, enc_channels[i + 1], enc_resblk_nums[i + 1]))

    self.upsample = nn.ModuleList()
    self.skip_conv = nn.ModuleList()
    self.dec_blocks = nn.ModuleList()
    for i in range(self.decoder_stages):
      self.upsample.append(ocnn.modules.OctreeDeconvGnRelu(
          dec_channels[i], dec_channels[i + 1], groups,
          kernel_size=[2], stride=2, nempty=self.nempty))
      skip_ch = enc_channels[self.encoder_stages - 1 - i]
      self.skip_conv.append(ocnn.modules.Conv1x1(
          dec_channels[i + 1] + skip_ch, dec_channels[i + 1], use_bias=False))
      self.dec_blocks.append(self._build_stage(
          octformer_cfg, dec_channels[i + 1], dec_resblk_nums[i]))

    self.header = MLP(dec_channels[-1], out_channels, out_channels)

  def _build_stage(self, octformer_cfg, channels, num_blocks):
    cfg = OctFormerStage.build_config(
        octformer_cfg, num_embed=channels, num_blocks=num_blocks)
    return OctFormerStage(cfg)

  def forward(self, octbvh: OctBVH, batch):
    depth = self.depth
    feats = get_input_feature(octbvh, batch, nempty=self.nempty, feature="TNA")

    tri_input = torch.cat(
        [feats['tri_verts'][depth], feats['tri_normals'][depth], feats['tri_areas'][depth]], dim=1)
    data = self.input_conv(tri_input, octbvh, depth)

    octree_t_cache = {}
    enc = {}
    data = self._run_stage(self.enc_blocks[0], data, octbvh, depth,
                           octree_t_cache)
    enc[depth] = data

    for i in range(self.encoder_stages):
      d = depth - i
      data = self.downsample[i](data, octbvh, d)
      data = self._run_stage(self.enc_blocks[i + 1], data, octbvh, d - 1,
                             octree_t_cache)
      enc[d - 1] = data

    bottleneck_depth = depth - self.encoder_stages
    for i in range(self.decoder_stages):
      d = bottleneck_depth + i
      data = self.upsample[i](data, octbvh, d)
      data = torch.cat([enc[d + 1], data], dim=1)
      data = self.skip_conv[i](data)
      data = self._run_stage(self.dec_blocks[i], data, octbvh, d + 1,
                             octree_t_cache)

    data = self.header(data)
    return data  # (nnum[depth], out_channels) or (nnum_nempty[depth], ...) when nempty

  def _run_stage(self, stage, data, octbvh, depth, cache):
    if depth not in cache:
      cache[depth] = OctreeT(
          octbvh, stage.blocks[0].attention.config,
          nempty=self.nempty, depth_list=[depth])
    octree_t = cache[depth]
    return stage(data, octree_t, None, depth=depth)


class OctEdgeVertexNet(nn.Module):
  """Builds face-corner vertex embeddings with compact vertex-octree context."""

  def __init__(self, config, in_channels: int, vert_channels: int):
    super().__init__()
    vertex_cfg = config.VertexOctree
    self.depth = config.depth
    self.nempty = True

    octree_channels = vertex_cfg.channels
    hidden_channels = vertex_cfg.hidden_channels
    self.input_conv = ocnn.modules.OctreeConvGnRelu(
        in_channels, octree_channels, vertex_cfg.groups,
        nempty=self.nempty)

    stage_cfg = OctFormerStage.build_config(
        config.OctFormer, num_embed=octree_channels,
        num_blocks=vertex_cfg.stage_blocks)
    self.stage = OctFormerStage(stage_cfg)

    self.context_proj = MLP(octree_channels, hidden_channels, vert_channels)
    self.fuse_mlp = MLP(
        in_channels + vert_channels + 6, hidden_channels, vert_channels)

  def forward(self, vert_input, face_to_vpos, octree_vertex, vertex_to_node):
    F_num, vert_per_face = vert_input.shape[:2]
    flat_input = vert_input.reshape(-1, vert_input.shape[-1])
    flat_pos = face_to_vpos.reshape(-1, 3)
    node_num = octree_vertex.nnum_nempty[self.depth].item()

    node_input = self._scatter_mean(flat_input, vertex_to_node, node_num)
    node_input = self.input_conv(node_input, octree_vertex, self.depth)
    octree_t = OctreeT(
        octree_vertex, self.stage.blocks[0].attention.config,
        nempty=self.nempty, depth_list=[self.depth])
    node_feature = self.stage(node_input, octree_t, None, depth=self.depth)
    node_feature = self.context_proj(node_feature)

    point_context = node_feature[vertex_to_node]
    node_pos = self._scatter_mean(flat_pos, vertex_to_node, node_num)
    local_delta = flat_pos - node_pos[vertex_to_node]
    fuse_input = torch.cat(
        [flat_input, point_context, flat_pos, local_delta], dim=-1)
    vert_embed = self.fuse_mlp(fuse_input)
    return vert_embed.reshape(F_num, vert_per_face, -1)

  def _scatter_mean(self, data, index, dim_size):
    out = data.new_zeros(dim_size, data.shape[1])
    out.scatter_add_(0, index.unsqueeze(1).expand_as(data), data)
    count = data.new_zeros(dim_size, 1)
    count.scatter_add_(
        0, index.unsqueeze(1), data.new_ones(data.shape[0], 1))
    return out / count.clamp(min=1.0)


class OctEdgeBVH(nn.Module):
  """OctEdge variant that builds an OctBVH from the input face soup, runs an
  OctFormer-UNet to get per-face features, then derives per-vertex embeddings
  by sending each face feature and vertex coordinate through a vertex octree
  network before edge matching and denoising.
  """

  def __init__(self, config):
    super().__init__()
    self.edge_cfg = config.EDGE
    self.unet = OctEdgeBVHUNet(config)

    face_channels = config.UNet.out_channels
    vert_hidden = config.vert_hidden
    vert_channels = config.vert_channels
    self.vertex_emb = OctEdgeVertexNet(
        config, face_channels + 3, vert_channels)
    self.denoise_head = MLP(vert_channels, vert_hidden, 3)
    self.offset_scale = config.offset_scale

    self.matching_head = build_matching_head(
        self.edge_cfg.matching_head, vert_channels)

  def _get_vertex_embeddings(self, batch):
    """Produce per-vertex embeddings (F, 3, C) for each face vertex."""
    octbvh = batch['octbvh']
    face_to_vpos = batch['face_to_vpos']
    face_to_node = batch['face_to_node']
    node_feat = self.unet(octbvh, batch)           # (nnum[d] or nnum_nempty[d], C_f)
    face_feat = node_feat[face_to_node]            # (F, C_f)

    # Concat face feature with each of the 3 vertex coordinates
    expanded = face_feat.unsqueeze(1).expand(-1, 3, -1)  # (F, 3, C_f)
    vert_input = torch.cat([face_to_vpos, expanded], dim=-1)  # (F, 3, 3+C_f)
    vert_embed = self.vertex_emb(
        vert_input, face_to_vpos, batch['octree_vertex'],
        batch['vertex_to_node'])
    return vert_embed

  def _get_edge_embeddings(self, vert_embed):
    """Produce per-vertex embeddings (E, 2, C) for each face's three edges."""
    C = vert_embed.shape[-1]
    edge_embed = vert_embed[:, [[0,1], [1,2],[0,2]], :].reshape(-1, 2, C)  # (E, 2, C)
    
    return edge_embed

  def _predict_offset(self, vert_embed):
    return torch.tanh(self.denoise_head(vert_embed))

  def forward(self, batch):
    query_pairs = batch['query_edge_pairs']
    gt_scores = batch['gt_edge_scores']

    vert_embed = self._get_vertex_embeddings(batch)
    edge_embed = self._get_edge_embeddings(vert_embed)

    edge_features_i = edge_embed[query_pairs[:, 0]]
    edge_features_j = edge_embed[query_pairs[:, 1]]

    v0_i = edge_features_i[:, 0]
    v1_i = edge_features_i[:, 1]
    v0_j = edge_features_j[:, 0]
    v1_j = edge_features_j[:, 1]

    diff_same = torch.cat([
        (v0_i - v0_j) ** 2,
        (v1_i - v1_j) ** 2,
    ], dim=-1)
    diff_flip = torch.cat([
        (v0_i - v1_j) ** 2,
        (v1_i - v0_j) ** 2,
    ], dim=-1)

    # A pair matches if either orientation does, so the pair logit is the larger
    # of the two rather than the minimum used under the old distance convention.
    logit_same = self.matching_head(diff_same)
    logit_flip = self.matching_head(diff_flip)
    pred_logits = torch.maximum(logit_same, logit_flip)

    output = {}
    output['edge_bce_loss'] = F.binary_cross_entropy_with_logits(
        pred_logits, gt_scores, pos_weight=self._pos_weight(gt_scores))
    # Regress in normalised units so the loss magnitude, and therefore the tuned
    # denoise_offset_loss weight, is independent of offset_scale. Targets beyond
    # the bound are clipped rather than dropped: the head should saturate towards
    # them, not be trained to reproduce a value it cannot represent.
    denoise_offset = self._predict_offset(vert_embed)
    target_offset = (batch['face_to_vpos_clean'] - batch['face_to_vpos'])
    target_offset = (target_offset / self.offset_scale).clamp(-1.0, 1.0)
    output['denoise_offset_loss'] = F.mse_loss(denoise_offset, target_offset)
    output['edge_accuracy'] = (
        (pred_logits > 0.0).float().eq(gt_scores).float().mean())
    return output

  def _pos_weight(self, gt_scores):
    """Per-batch ``neg/pos`` weight so the ~5% positives are not drowned out.

    Computed from the batch rather than a fixed constant because the positive
    ratio moves with the candidate generator and the negative sampling mix.
    """
    if not self.edge_cfg.balanced_bce:
      return None
    num_pos = gt_scores.sum()
    return (gt_scores.numel() - num_pos) / num_pos.clamp(min=1.0)

  @torch.no_grad()
  def generate(self, batch):
    """Reconstruct a mesh, with denoising and learned matching independently
    switchable via ``EDGE.vertex_source`` and ``EDGE.score_source``:
      distance + noisy     distance + denoised
      embedding + noisy    embedding + denoised (default, full model)
    ``vertex_source`` picks the positions used for candidate generation and the
    final vertex merge; ``score_source`` picks whether pair scores come from raw
    L2 on those positions or from the learned matching head.
    """
    face_to_vpos = batch['face_to_vpos']
    E = face_to_vpos.shape[0] * 3
    score_source = self.edge_cfg.score_source
    vertex_source = self.edge_cfg.vertex_source

    # Neither head is needed when both switches are off, so skip the UNet.
    needs_network = score_source == 'embedding' or vertex_source == 'denoised'
    vert_embed = self._get_vertex_embeddings(batch) if needs_network else None

    if vertex_source == 'denoised':
      denoise_offset = self._predict_offset(vert_embed) * self.offset_scale
      match_vpos = torch.clamp(face_to_vpos + denoise_offset, -1.0, 1.0)
      batch['face_to_vpos_denoised'] = match_vpos
    else:
      match_vpos = face_to_vpos

    query_pairs = edge_utils.get_query_edge_pairs(
        match_vpos, mode=self.edge_cfg.matching_method,
        matching_size=self.edge_cfg.matching_size)

    # Both branches produce a lower-is-better cost, but on different scales: raw
    # L2 endpoint distance versus ``1 - P(match)``, so the cutoff switches too.
    if score_source == 'embedding':
      edge_features = self._get_edge_embeddings(vert_embed)
      score_fn = self.matching_head.cost
      score_threshold = 1.0 - self.edge_cfg.match_prob_threshold
    else:
      edge_features = match_vpos[:, [[0, 1], [1, 2], [0, 2]]].reshape(-1, 2, 3)
      score_fn = None
      score_threshold = self.edge_cfg.score_threshold
    edge_scores, should_flip = edge_utils.compute_edge_scores_with_flip(
        edge_features[query_pairs[:, 0]], edge_features[query_pairs[:, 1]],
        score_fn=score_fn)

    # The greedy matcher has no internal gating, so drop hopeless candidates here
    # to keep both matchers comparable. Redundant for the robust matcher.
    keep = edge_scores < score_threshold
    edge_matches, match_should_flip = edge_utils.match_edges_with_flip(
        edge_scores[keep], query_pairs[keep], should_flip[keep], E,
        self.edge_cfg, match_vpos, score_threshold=score_threshold)

    metrics = edge_utils.compute_edge_generation_metrics(
        batch, query_pairs, edge_scores, edge_matches)
    metrics.update(edge_utils.compute_vertex_position_metrics(batch, match_vpos))
    metrics['num_kept_pairs'] = keep.sum()
    metrics['edge_match_ratio'] = 2.0 * edge_matches.shape[0] / E

    mesh = edge_utils.build_mesh_from_edge_matches(
        match_vpos.detach().cpu(), edge_matches, match_should_flip)
    return mesh, metrics
