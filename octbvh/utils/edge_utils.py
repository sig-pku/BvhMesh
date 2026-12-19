from collections import Counter

import networkx as nx
import numpy as np
import trimesh
import torch
from ocnn.octree import shuffled_key

# Constants for spatial sorting
_SORT_SCALE_X = 1e6
_SORT_SCALE_Y = 1e3
_SORT_SCALE_Z = 1.0


def sort_vertices_by_xyz(vertices: torch.Tensor) -> torch.Tensor:
  """Sort vertices by XYZ coordinates using a weighted key.

  Args:
    vertices: (..., N, 3) tensor of vertex positions

  Returns:
    sorted_vertices: (..., N, 3) sorted vertices
    sorted_indices: (..., N) indices that sort the original vertices
  """
  key = (vertices[..., 0] * _SORT_SCALE_X +
         vertices[..., 1] * _SORT_SCALE_Y +
         vertices[..., 2] * _SORT_SCALE_Z)
  sorted_indices = torch.argsort(key, stable=True, dim=-1)
  sorted_vertices = torch.gather(
      vertices, dim=-2, index=sorted_indices.unsqueeze(-1).expand_as(vertices))
  return sorted_vertices, sorted_indices


def build_edge_pairs_watertight(edge_unique_inverse: torch.Tensor) -> torch.Tensor:
  """
  Build edge pair index from unique edge indices.
  mesh.edges_unique[mesh.edges_unique_inverse] == mesh.edges_sorted
  input:
        edges_unique_inverse: (N,)  第 i 次边出现对应的唯一无向边 ID
        faces:
  example:
        F0: (0,1,2) -> edges occurrences 0:(0,1) 1:(1,2) 2:(0,2)
        F1: (0,1,3) -> occurrences 3:(0,1) 4:(1,3) 5:(0,3)
        F2: (0,2,3) -> occurrences 6:(0,2) 7:(2,3) 8:(0,3)
        F3: (1,2,3) -> occurrences 9:(1,2) 10:(2,3) 11:(1,3)

        edges_unique (字典序):
        0:(0,1) 1:(0,2) 2:(0,3) 3:(1,2) 4:(1,3) 5:(2,3)

        edges_unique_inverse (按 occurrence 顺序):
        [0,3,1,0,4,2,1,5,2,3,5,4]

        排序得到原始下标:
        [0,3,2,6,5,8,1,9,4,11,7,10]
        reshape -> 成对:
        [[0,3],[2,6],[5,8],[1,9],[4,11],[7,10]]
  output:
        edge_pairs: (N,2)
  """
  N = len(edge_unique_inverse)
  _, sorted_eid = torch.sort(edge_unique_inverse, stable=True)  # 按唯一边索引排序
  # 此时sorted_eid[i]是值为i的2个位置，对应唯一边i
  sorted_eid = sorted_eid.reshape(-1, 2)
  edge_pairs = torch.empty_like(edge_unique_inverse)
  edge_pairs[sorted_eid[:, 0]] = sorted_eid[:, 1]  # 边2的配对是边5
  edge_pairs[sorted_eid[:, 1]] = sorted_eid[:, 0]  # 边5的配对是边2
  edge_pairs = torch.stack(
      [torch.arange(len(edge_unique_inverse), device=edge_pairs.device), edge_pairs], dim=1
  )
  return edge_pairs


def build_edge_pairs(face_to_vid: torch.Tensor):
  edge_to_vid = face_to_vid[:, [
      [0, 1], [1, 2], [0, 2]]].reshape(-1, 2)  # (F*3, 2)
  edge_unique, edge_unique_inverse = torch.unique(
      edge_to_vid, return_inverse=True, dim=0)

  N = len(edge_unique_inverse)
  device = edge_unique_inverse.device

  # 1. 分组：找到共享相同唯一ID的原始边索引（与原函数逻辑相同）
  # 此时sorted_eid[i]是值为i的多个位置，对应唯一边i
  sorted_unique, sorted_eid = torch.sort(edge_unique_inverse)

  # 找出组边界（每个唯一边开始位置）
  boundaries = torch.where(torch.cat(
      [torch.tensor([True], device=device), sorted_unique[1:] != sorted_unique[:-1]]))[0]
  boundaries = torch.cat([boundaries, torch.tensor([N], device=device)])  # 添加结尾

  edge_pairs = []
  # 2. 遍历的是 "组" 的数量，而不是 N
  for i in range(len(boundaries) - 1):
    start = boundaries[i]
    end = boundaries[i + 1]

    # 获取该组所有边的原始索引
    group_eid = sorted_eid[start:end]
    group_eid = group_eid[torch.randperm(len(group_eid))]  # 打乱顺序

    # 通过移位构建配对关系
    if len(group_eid) == 1:
      shift = 0
    else:
      shift = torch.randint(1, len(group_eid), (1,)).item()  # 随机偏移量
    shifted_eid = torch.roll(group_eid, shifts=shift, dims=0)
    edge_pairs.append(torch.stack([group_eid, shifted_eid], dim=1))

  edge_pairs = torch.cat(edge_pairs)
  edge_pairs = edge_pairs[torch.sort(edge_pairs[:, 0])[1]]  # 按源边排序
  assert (edge_pairs[:, 0] == torch.arange(N, device=device)).all()
  return edge_pairs

def build_sorted_faces(mesh, device="cpu"):
  # All in XYZ position order
  # (F, 3) faces in the mesh
  face_to_vid = torch.tensor(mesh.faces, dtype=torch.int64, device=device) # (F, 3)
  face_to_vpos = torch.tensor(  # (F, 3, 3) vertices in each face
      mesh.vertices[mesh.faces], dtype=torch.float32, device=device)
  face_to_vpos, sorted_indices = sort_vertices_by_xyz(face_to_vpos)
  # (F, 3) sorted face indices
  face_to_vid = torch.gather(face_to_vid, 1, sorted_indices)
  return face_to_vid, face_to_vpos


def greedy_edge_matching(weight_matrix, edge_pairs, E):
  """Greedy algorithm for maximum bipartite matching (non-optimal).

  Args:
    weight_matrix: (P,) tensor of edge pair weights
    edge_pairs: (P, 2) tensor of edge pair indices
    E: total number of edges

  Returns:
    match_indices: (M, 2) tensor of matched edge pairs
    match_weights: (M,) tensor of match weights
  """
  device = weight_matrix.device
  weight_matrix = weight_matrix.reshape(-1)

  # Sort by weight on GPU
  sorted_indices = torch.argsort(weight_matrix)
  sorted_weights = weight_matrix[sorted_indices]
  sorted_pairs = edge_pairs[sorted_indices]

  # Create matched mask on GPU
  matched = torch.zeros(E, dtype=torch.bool, device=device)
  valid_matches = []

  # Vectorized matching: check both edges not matched
  for idx in range(len(sorted_pairs)):
    edge_i, edge_j = sorted_pairs[idx]
    if not matched[edge_i] and not matched[edge_j]:
      valid_matches.append(idx)
      matched[edge_i] = True
      matched[edge_j] = True
      if matched.sum() >= E:
        break

  # Only transfer final results to CPU
  if valid_matches:
    valid_indices = torch.tensor(valid_matches, device=device)
    match_indices = sorted_pairs[valid_indices]
    match_weights = sorted_weights[valid_indices]
  else:
    match_indices = torch.empty((0, 2), dtype=torch.int64, device=device)
    match_weights = torch.empty(0, dtype=torch.float32, device=device)

  return match_indices, match_weights


class _TopologyUnionFind:
  """Incrementally merges face corners while preserving orientable manifold triangles."""

  def __init__(self, face_vertices: np.ndarray):
    num_faces = face_vertices.shape[0]
    self.faces = np.arange(num_faces * 3, dtype=np.int64).reshape(-1, 3)
    self.parent = np.arange(num_faces * 3, dtype=np.int64)
    self.incident_faces = [{corner // 3} for corner in range(num_faces * 3)]
    # Undirected edge -> {face_id: direction}, where direction is 0 if u < v else 1.
    self.edge_faces: dict[tuple[int, int], dict[int, int]] = {}
    self.face_counts = Counter()
    # Parity union-find over faces: face_parity[f] == flip(f) ^ flip(face_parent[f]).
    self.face_parent = list(range(num_faces))
    self.face_parity = [0] * num_faces
    self.face_rank = [0] * num_faces
    for face_id, face in enumerate(self.faces):
      roots = tuple(int(vertex) for vertex in face)
      for key, direction in self._directed_edges(roots):
        self.edge_faces.setdefault(key, {})[face_id] = direction
      self.face_counts[tuple(sorted(roots))] += 1

  def find(self, item: int) -> int:
    while self.parent[item] != item:
      item = int(self.parent[item])
    return item

  @staticmethod
  def _directed_edges(roots: tuple[int, int, int]) -> tuple[tuple[tuple[int, int], int], ...]:
    edges = []
    for first, second in ((0, 1), (1, 2), (2, 0)):
      u, v = roots[first], roots[second]
      edges.append(((u, v), 0) if u < v else ((v, u), 1))
    return tuple(edges)

  def _face_roots(self, face_id: int) -> tuple[int, int, int]:
    return tuple(self.find(int(vertex)) for vertex in self.faces[face_id])

  def _find_face(self, face_id: int) -> tuple[int, int]:
    path = []
    cur = face_id
    while self.face_parent[cur] != cur:
      path.append(cur)
      cur = self.face_parent[cur]
    root = cur
    acc = 0
    for node in reversed(path):
      acc ^= self.face_parity[node]
      self.face_parent[node] = root
      self.face_parity[node] = acc
    return root, acc

  def _union_face_parity(self, face_a: int, face_b: int, rel: int) -> None:
    root_a, parity_a = self._find_face(face_a)
    root_b, parity_b = self._find_face(face_b)
    if root_a == root_b:
      return
    if self.face_rank[root_a] < self.face_rank[root_b]:
      root_a, root_b = root_b, root_a
      parity_a, parity_b = parity_b, parity_a
    self.face_parent[root_b] = root_a
    self.face_parity[root_b] = parity_a ^ parity_b ^ rel
    if self.face_rank[root_a] == self.face_rank[root_b]:
      self.face_rank[root_a] += 1

  @staticmethod
  def _merge_groups(root_pairs: list[tuple[int, int]]) -> dict[int, list[int]]:
    roots = sorted({root for pair in root_pairs for root in pair})
    parent = {root: root for root in roots}

    def find(root: int) -> int:
      while parent[root] != root:
        root = parent[root]
      return root

    for first, second in root_pairs:
      first_root = find(first)
      second_root = find(second)
      if first_root != second_root:
        parent[max(first_root, second_root)] = min(first_root, second_root)

    groups = {}
    for root in roots:
      groups.setdefault(find(root), []).append(root)
    return groups

  def try_union(self, vertex_pairs: list[tuple[int, int]]) -> bool:
    root_pairs = [(self.find(first), self.find(second)) for first, second in vertex_pairs]
    groups = self._merge_groups(root_pairs)
    root_map = {
        member: representative
        for representative, members in groups.items()
        for member in members
    }

    affected_faces = set().union(*(
        self.incident_faces[root] for members in groups.values() for root in members))
    removed_edges: dict[tuple[int, int], set[int]] = {}
    added_edges: dict[tuple[int, int], dict[int, int]] = {}
    old_faces, new_faces = Counter(), Counter()
    for face_id in affected_faces:
      old_roots = self._face_roots(face_id)
      new_roots = tuple(root_map.get(root, root) for root in old_roots)
      if len(set(new_roots)) < 3:
        return False
      for key, _ in self._directed_edges(old_roots):
        removed_edges.setdefault(key, set()).add(face_id)
      for key, direction in self._directed_edges(new_roots):
        added_edges.setdefault(key, {})[face_id] = direction
      old_faces[tuple(sorted(old_roots))] += 1
      new_faces[tuple(sorted(new_roots))] += 1

    if any(self.face_counts[key] - old_faces[key] + count > 1
           for key, count in new_faces.items()):
      return False

    # Check manifold edge degree <= 2 and collect pairwise relative-flip constraints.
    constraints: list[tuple[int, int, int]] = []
    for key, additions in added_edges.items():
      removed = removed_edges.get(key)
      existing = self.edge_faces.get(key)
      if existing:
        remaining = [(fid, d) for fid, d in existing.items()
                     if removed is None or fid not in removed]
      else:
        remaining = []
      post_count = len(remaining) + len(additions)
      if post_count > 2:
        return False
      if post_count == 2:
        (face_a, dir_a), (face_b, dir_b) = remaining + list(additions.items())
        # Same-direction traversal requires a relative flip (1); opposite requires none (0).
        constraints.append((face_a, face_b, int(dir_a == dir_b)))

    # Speculatively validate all parity constraints together before mutating state.
    temp_parent: dict[int, int] = {}
    temp_parity: dict[int, int] = {}

    def find_face_speculative(face_id: int) -> tuple[int, int]:
      parity = 0
      cur = face_id
      while True:
        parent = temp_parent[cur] if cur in temp_parent else self.face_parent[cur]
        if parent == cur:
          return cur, parity
        parity ^= temp_parity[cur] if cur in temp_parity else self.face_parity[cur]
        cur = parent

    for face_a, face_b, rel in constraints:
      root_a, parity_a = find_face_speculative(face_a)
      root_b, parity_b = find_face_speculative(face_b)
      if root_a == root_b:
        if (parity_a ^ parity_b) != rel:
          return False
      else:
        temp_parent[root_b] = root_a
        temp_parity[root_b] = parity_a ^ parity_b ^ rel

    for key, fids in removed_edges.items():
      bucket = self.edge_faces[key]
      for fid in fids:
        del bucket[fid]
      if not bucket:
        del self.edge_faces[key]
    for key, additions in added_edges.items():
      self.edge_faces.setdefault(key, {}).update(additions)

    self.face_counts.subtract(old_faces)
    for representative, members in groups.items():
      incident_faces = set().union(*(self.incident_faces[root] for root in members))
      for root in members:
        self.parent[root] = representative
      self.incident_faces[representative] = incident_faces
    self.face_counts.update(new_faces)

    for face_a, face_b, rel in constraints:
      self._union_face_parity(face_a, face_b, rel)
    return True


def _canonical_candidates(scores, edge_pairs, should_flip, num_edges):
  pairs = edge_pairs.detach().cpu().numpy()
  scores = scores.detach().float().cpu().reshape(-1).numpy()
  should_flip = should_flip.detach().cpu().numpy()
  pairs = np.sort(pairs, axis=1)
  keys = pairs[:, 0] * num_edges + pairs[:, 1]
  order = np.lexsort((scores, keys))
  sorted_keys = keys[order]
  keep = np.r_[True, sorted_keys[1:] != sorted_keys[:-1]]
  selected = order[keep]
  return pairs[selected], scores[selected], should_flip[selected]


def _candidate_ranks(pairs: np.ndarray, scores: np.ndarray, num_edges: int):
  ranks = np.empty((len(pairs), 2), dtype=np.int64)
  counts = np.zeros(num_edges, dtype=np.int64)
  for candidate_id in np.argsort(scores, kind='stable'):
    first, second = pairs[candidate_id]
    ranks[candidate_id] = counts[first], counts[second]
    counts[first] += 1
    counts[second] += 1
  return ranks


def _edge_corner_pairs(num_edges: int, pairs: np.ndarray, should_flip: np.ndarray):
  face_corners = np.arange(num_edges).reshape(-1, 3)
  edge_corners = face_corners[:, [[0, 1], [1, 2], [0, 2]]].reshape(-1, 2)
  candidate_corners = edge_corners[pairs]
  candidate_corners[should_flip, 1] = candidate_corners[should_flip, 1, ::-1]
  return candidate_corners.transpose(0, 2, 1)


def _topology_filter(face_vertices, pairs, scores, should_flip, eligible, initial_ids):
  num_edges = face_vertices.shape[0] * 3
  corner_pairs = _edge_corner_pairs(num_edges, pairs, should_flip)
  topology = _TopologyUnionFind(face_vertices)
  matched = np.zeros(num_edges, dtype=bool)
  selected = []
  initial_ids = set(initial_ids)
  order = sorted(initial_ids, key=lambda candidate_id: scores[candidate_id])
  order.extend(candidate_id for candidate_id in np.argsort(scores)
               if eligible[candidate_id] and candidate_id not in initial_ids)
  for candidate_id in order:
    first, second = pairs[candidate_id]
    if matched[first] or matched[second]:
      continue
    if not topology.try_union(corner_pairs[candidate_id].tolist()):
      continue
    matched[first] = True
    matched[second] = True
    selected.append(candidate_id)
  return set(selected)


def _max_weight_matching_by_component(graph):
  """Exact max-weight matching, solved one connected component at a time.

  No edge of the matching can cross components, so the union of per-component
  optima is the optimum of the whole graph. The blossom algorithm is O(V^3), and
  the candidate graph is built from a knn neighbourhood, so it fragments into
  many tiny components: solving them separately turns one V^3 into a much
  smaller sum of Vi^3 while returning the identical matching.
  """
  matching = set()
  for component in nx.connected_components(graph):
    if len(component) < 2:
      continue
    subgraph = graph.subgraph(component)
    matching |= nx.max_weight_matching(
        subgraph, maxcardinality=False, weight='weight')
  return matching


def robust_edge_matching(scores, edge_pairs, should_flip, face_to_vpos, edge_cfg,
                         score_threshold):
  """Sparse global partial matching, then a topology-safe greedy pass.

  The global matching only supplies a seeding order; ``_topology_filter`` is what
  guarantees manifoldness, and it may drop or add pairs relative to the matching.

  ``score_threshold`` is passed in rather than read from ``edge_cfg`` because the
  score scale depends on the caller: raw L2 endpoint distance for the geometric
  baseline versus ``1 - sigmoid(logit)`` for the learned matching head.
  """
  device = edge_pairs.device
  if edge_pairs.shape[0] == 0:
    return (
        torch.empty((0, 2), dtype=torch.long, device=device),
        torch.empty(0, dtype=torch.bool, device=device),
    )
  num_edges = face_to_vpos.shape[0] * 3
  pairs, scores, should_flip = _canonical_candidates(
      scores, edge_pairs, should_flip, num_edges)

  face_vertices = face_to_vpos.detach().float().cpu().numpy()
  ranks = _candidate_ranks(pairs, scores, num_edges)
  eligible = (
      (scores < score_threshold)
      & (ranks[:, 0] < edge_cfg.global_rank)
      & (ranks[:, 1] < edge_cfg.global_rank))

  graph = nx.Graph()
  for candidate_id in np.flatnonzero(eligible):
    first, second = (int(edge) for edge in pairs[candidate_id])
    graph.add_edge(
        first, second,
        weight=float(score_threshold - scores[candidate_id]),
        candidate_id=int(candidate_id))
  matching = _max_weight_matching_by_component(graph)
  pair_to_id = {tuple(pair): candidate_id for candidate_id, pair in enumerate(pairs.tolist())}
  initial_ids = {pair_to_id[tuple(sorted(pair))] for pair in matching}
  selected_ids = _topology_filter(
      face_vertices, pairs, scores, should_flip, eligible, initial_ids)

  selected = np.asarray(sorted(selected_ids), dtype=np.int64)
  edge_matches = torch.from_numpy(pairs[selected]).to(device=device, dtype=torch.long)
  match_should_flip = torch.from_numpy(should_flip[selected]).to(device=device)
  return edge_matches, match_should_flip


def min_edge_matching(weight_matrix, edge_pairs, E):
  match_weights, match_indices = torch.min(weight_matrix, dim=1)
  match_indices = torch.stack(
      [torch.arange(E, device=weight_matrix.device), match_indices], dim=1)  # (E, 2)
  return match_indices, match_weights


def reconstruct_mesh_from_edges(face_vertices, edge_matches, should_flip=None):
  """Reconstruct mesh by merging vertices based on edge matches using Union-Find.

  Args:
    face_vertices: (F, 3, 3) tensor of face vertex positions
    edge_matches: (M, 2) tensor of matched edge pairs
    should_flip: (M,) optional bool tensor indicating if edge orientation should flip

  Returns:
    V: (V, 3) tensor of merged vertex positions
    F: (F, 3) tensor of face indices into V
  """
  F = face_vertices.shape[0]
  device = face_vertices.device

  # Union-Find with path compression
  parents = torch.arange(F * 3, device=device)

  def find(v):
    """Find root with path compression."""
    root = v
    while parents[root] != root:
      root = parents[root]
    # Path compression
    while parents[v] != root:
      next_v = parents[v]
      parents[v] = root
      v = next_v
    return root

  def union(v1, v2):
    """Union two vertices by root."""
    root1 = find(v1)
    root2 = find(v2)
    if root1 != root2:
      # Always attach larger root to smaller for consistency
      if root1 < root2:
        parents[root2] = root1
      else:
        parents[root1] = root2

  # Build edge to vertex index mapping: (F*3, 2)
  # Each face has 3 edges: (v0,v1), (v1,v2), (v0,v2)
  face_vertex_indices = torch.arange(F * 3, device=device).reshape(F, 3)
  edge_to_vertices = face_vertex_indices[:, [[0, 1], [1, 2], [0, 2]]].reshape(-1, 2)

  # Merge vertices based on edge matches
  for i, (edge_i, edge_j) in enumerate(edge_matches):
    v0_i, v1_i = edge_to_vertices[edge_i]
    v0_j, v1_j = edge_to_vertices[edge_j]

    if should_flip is not None and should_flip[i]:
      # Flip: match v0_i with v1_j, v1_i with v0_j
      union(v0_i, v1_j)
      union(v1_i, v0_j)
    else:
      # No flip: match v0_i with v0_j, v1_i with v1_j
      union(v0_i, v0_j)
      union(v1_i, v1_j)

  # Finalize all roots (path compression already done in find)
  for p in range(F * 3):
    parents[p] = find(p)

  # Map old vertex indices to new unique indices
  unique_roots, inverse_indices = torch.unique(parents, return_inverse=True)
  new_faces = inverse_indices.reshape(F, 3)

  # Compute new vertex positions by averaging
  num_vertices = len(unique_roots)
  new_vertices = torch.zeros((num_vertices, 3), dtype=torch.float32, device=device)
  new_vertices = new_vertices.scatter_reduce(
      0, inverse_indices.unsqueeze(-1).expand(-1, 3),
      face_vertices.reshape(-1, 3),
      reduce='mean', include_self=False
  )

  return new_vertices, new_faces


def get_query_edge_pairs(face_to_vpos: torch.Tensor,
                         mode: str = 'window',
                         matching_size: int = 10) -> torch.Tensor:
  """Generate query edge pairs for edge matching.

  Args:
    face_to_vpos: (F, 3, 3) face vertex positions
    mode: 'full', 'window', or 'knn'
    matching_size: size of the matching window or number of nearest neighbors

  Returns:
    query_pairs: (P, 2) tensor of edge pair indices
  """
  device = face_to_vpos.device
  E = face_to_vpos.shape[0] * 3

  edge_to_vpos = face_to_vpos[:, [[0, 1], [1, 2], [0, 2]]].reshape(-1, 2, 3)
  edge_midpoints = (edge_to_vpos[:, 0] + edge_to_vpos[:, 1]) / 2.0

  if mode == 'full':
    query_pairs = torch.meshgrid(
        torch.arange(E, device=device),
        torch.arange(E, device=device),
        indexing='ij')
    src_eid, tgt_eid = query_pairs[0].reshape(-1), query_pairs[1].reshape(-1)
  elif mode == 'window':
    src_eid, tgt_eid = find_candidate_pairs_by_window(
        edge_midpoints, matching_size, E, device)    
  elif mode == 'knn':
    src_eid, tgt_eid = find_candidate_pairs_by_knn(
        edge_midpoints, matching_size, device)
  else:
    raise ValueError(f"Unknown mode: {mode}")

  same_triangle_mask = (src_eid // 3) != (tgt_eid // 3)
  src_eid = src_eid[same_triangle_mask]
  tgt_eid = tgt_eid[same_triangle_mask]
  query_pairs = torch.stack([src_eid, tgt_eid], dim=1)
  query_pairs = torch.unique(query_pairs, dim=0)

  return query_pairs


def sort_edges(edge_midpoints: torch.Tensor, depth: int = 16) -> torch.Tensor:
  """Sort edges by Z-order curve based on their midpoints.

  Args:
    edge_midpoints: (E, 3) tensor of edge midpoint positions
    depth: octree depth for Z-order encoding

  Returns:
    edge_zorder: (E,) tensor of indices that sort edges by Z-order
  """
  scale = 2 ** (depth - 1)
  scaled_midpoints = (edge_midpoints + 1.0) * scale
  keys = shuffled_key.xyz2key(
      scaled_midpoints[:, 0],
      scaled_midpoints[:, 1],
      scaled_midpoints[:, 2],
      depth=depth
  )
  return torch.argsort(keys)


def find_candidate_pairs_by_window(edge_midpoints: torch.Tensor,
                                   window_size: int,
                                   E: int,
                                   device) -> tuple:
  edge_zorder = sort_edges(edge_midpoints)
  offsets = torch.arange(-window_size, window_size + 1, device=device)
  offsets = offsets[offsets != 0]
  src = torch.arange(E, device=device)
  src_exp = src.unsqueeze(1).expand(-1, offsets.shape[0])
  tgt_exp = src_exp + offsets.unsqueeze(0)
  src_flat = src_exp.reshape(-1)
  tgt_flat = tgt_exp.reshape(-1)

  valid = (tgt_flat >= 0) & (tgt_flat < E)
  src_flat = src_flat[valid]
  tgt_flat = tgt_flat[valid]

  src_eid = edge_zorder[src_flat]
  tgt_eid = edge_zorder[tgt_flat]

  return src_eid, tgt_eid


def find_candidate_pairs_by_knn(edge_midpoints: torch.Tensor,
                                k: int,
                                device) -> tuple:
  """Find candidate edge pairs using K-nearest neighbors on edge midpoints.

  Args:
    edge_midpoints: (E, 3) tensor of edge midpoint positions
    k: number of nearest neighbors
    device: torch device

  Returns:
    src_eid: (E*k,) source edge indices
    tgt_eid: (E*k,) target edge indices
  """
  E = edge_midpoints.shape[0]
  if E <= 1:
    empty = torch.empty(0, dtype=torch.long, device=device)
    return empty, empty

  # Cap k so we never request more neighbors than exist (excluding self).
  k_eff = min(k, E - 1)

  max_cdist_elems = 512 * 1024 * 1024
  chunk_size = max(1, min(E, max_cdist_elems // E))
  src_chunks = []
  tgt_chunks = []
  for start in range(0, E, chunk_size):
    end = min(start + chunk_size, E)
    dist_matrix = torch.cdist(edge_midpoints[start:end], edge_midpoints, p=2)
    rows = torch.arange(end - start, device=device)
    cols = torch.arange(start, end, device=device)
    dist_matrix[rows, cols] = float('inf')
    _, knn_indices = torch.topk(dist_matrix, k=k_eff, dim=1, largest=False)
    src = torch.arange(start, end, device=device).unsqueeze(1).expand(-1, k_eff).reshape(-1)
    src_chunks.append(src)
    tgt_chunks.append(knn_indices.reshape(-1))

  src_eid = torch.cat(src_chunks)
  tgt_eid = torch.cat(tgt_chunks)

  return src_eid, tgt_eid


def compute_edge_scores_with_flip(edge_features_i, edge_features_j,
                                  score_fn=None):
  """Compute edge matching scores considering both orientations.

  Args:
    edge_features_i: (P, 2, D) features for source edges, where each edge has
                     [v0_feat, v1_feat]. D can be 3 (xyz) or C (embedding dim)
    edge_features_j: (P, 2, D) features for target edges
    score_fn: optional callable mapping squared differences to a lower-is-better
              cost, e.g. ``MatchingHead.cost``. If None, returns the sum of L2
              endpoint distances directly.

  Returns:
    scores: (P,) best matching costs (minimum of same/flip orientations)
    should_flip: (P,) bool tensor indicating if flip orientation is better
  """
  v0_i = edge_features_i[:, 0]  # (P, D)
  v1_i = edge_features_i[:, 1]  # (P, D)
  v0_j = edge_features_j[:, 0]  # (P, D)
  v1_j = edge_features_j[:, 1]  # (P, D)

  # Compute squared differences for both orientations
  # Same orientation: v0_i <-> v0_j, v1_i <-> v1_j
  diff_same = torch.cat([
      (v0_i - v0_j) ** 2,
      (v1_i - v1_j) ** 2
  ], dim=-1)  # (P, 2*D)

  # Flip orientation: v0_i <-> v1_j, v1_i <-> v0_j
  diff_flip = torch.cat([
      (v0_i - v1_j) ** 2,
      (v1_i - v0_j) ** 2
  ], dim=-1)  # (P, 2*D)

  if score_fn is not None:
    # Custom cost function (e.g. a matching head's ``cost``)
    score_same = score_fn(diff_same)
    score_flip = score_fn(diff_flip)
  else:
    # Use L2 distance: sqrt(sum of squared differences)
    D = v0_i.shape[-1]
    score_same = diff_same[:, :D].sum(dim=-1).sqrt() + diff_same[:, D:].sum(dim=-1).sqrt()
    score_flip = diff_flip[:, :D].sum(dim=-1).sqrt() + diff_flip[:, D:].sum(dim=-1).sqrt()

  # Choose minimum score (best match)
  scores = torch.minimum(score_same, score_flip)
  should_flip = score_flip < score_same

  return scores, should_flip


def match_edges_with_flip(scores, candidate_pairs, should_flip, E, edge_cfg,
                          face_to_vpos=None, score_threshold=None):
  """Match candidate edges with the configured strategy.

  Args:
    scores: (P,) matching costs for candidate pairs (lower is better)
    candidate_pairs: (P, 2) candidate edge pair indices
    should_flip: (P,) flip flags for candidate pairs
    E: total number of edges
    edge_cfg: edge matching configuration
    face_to_vpos: (F, 3, 3) positions required by robust matching
    score_threshold: cost cutoff used by the robust matcher; defaults to
      ``edge_cfg.score_threshold``, which is on the raw L2 distance scale

  Returns:
    edge_matches: (M, 2) matched edge pairs
    match_should_flip: (M,) flip flags for matches
  """
  if score_threshold is None:
    score_threshold = edge_cfg.score_threshold
  if edge_cfg.matching == 'robust':
    return robust_edge_matching(
        scores, candidate_pairs, should_flip, face_to_vpos, edge_cfg,
        score_threshold)
  if edge_cfg.matching != 'greedy':
    raise ValueError(f'Unknown edge matching method: {edge_cfg.matching}')

  edge_matches, _ = greedy_edge_matching(scores, candidate_pairs, E)

  # Build a mapping from (e0, e1) -> should_flip for fast lookup
  device = candidate_pairs.device
  pair_keys = candidate_pairs[:, 0] * E + candidate_pairs[:, 1]
  pair_to_flip = {key.item(): flip.item()
                  for key, flip in zip(pair_keys, should_flip)}

  # Vectorized lookup for matched pairs
  match_keys = edge_matches[:, 0] * E + edge_matches[:, 1]
  match_should_flip = torch.tensor(
      [pair_to_flip.get(key.item(), False) for key in match_keys],
      dtype=torch.bool, device=device)

  return edge_matches, match_should_flip


def build_mesh_from_edge_matches(face_to_vpos_cpu, edge_pairs, should_flip):
  """Build trimesh from edge pairs using Union-Find vertex merging.

  Args:
    face_to_vpos_cpu: (F, 3, 3) face vertices on CPU
    edge_pairs: (M, 2) matched edge pairs
    should_flip: (M,) flip flags

  Returns:
    trimesh.Trimesh: reconstructed mesh with unified per-component face normals
  """
  V, F = reconstruct_mesh_from_edges(face_to_vpos_cpu, edge_pairs, should_flip)
  mesh = trimesh.Trimesh(
      vertices=V.cpu().numpy(), faces=F.cpu().numpy(), process=False)
  if len(mesh.faces) > 0:
    mesh.fix_normals(multibody=True)
  return mesh


def compute_vertex_position_metrics(batch, match_vpos):
  """Per-vertex L2 error of the positions actually used for reconstruction.

  Returns an empty dict when ``face_to_vpos_clean`` is not available, e.g. during
  inference where there is no ground truth. ``input_vertex_l2_error`` measures
  the raw noisy input and is identical across ablation variants, so the ratio
  isolates what the denoise head contributes.
  """
  if 'face_to_vpos_clean' not in batch:
    return {}
  clean_vpos = batch['face_to_vpos_clean']
  match_error = (match_vpos - clean_vpos).norm(dim=-1).mean()
  input_error = (batch['face_to_vpos'] - clean_vpos).norm(dim=-1).mean()
  return {
      'vertex_l2_error': match_error,
      'input_vertex_l2_error': input_error,
      'vertex_l2_error_ratio': match_error / input_error,
  }


def compute_edge_generation_metrics(batch, query_pairs, edge_scores,
                                    edge_matches):
  """Compare generated edge predictions against ``gt_edge_pairs`` from batch.

  Returns an empty dict when ``gt_edge_pairs`` is not available.

  Score conventions (match the dataset and ``forward()``):
    - ``edge_scores`` is always a lower-is-better cost, either raw L2 endpoint
      distance or ``1 - P(match)`` from the learned head.

  Reports:
    - ``score_recall_at_1``: fraction of source edges whose lowest-scoring
      candidate is the ground-truth partner. Threshold-free and matcher-free, so
      it isolates the quality of the scoring function itself.
    - ``match_recall``: fraction of finally-matched edges whose chosen partner
      equals the ground-truth partner.
    - sizes: ``num_query_pairs``, ``num_gt_positives_in_candidates``,
      ``num_matches``.
  """
  if 'gt_edge_pairs' not in batch:
    return {}

  gt_edge_pairs = batch['gt_edge_pairs']
  is_gt_pair = query_pairs[:, 1] == gt_edge_pairs[query_pairs[:, 0], 1]
  metrics = {
      'num_query_pairs': torch.tensor(query_pairs.shape[0]),
      'num_gt_positives_in_candidates': is_gt_pair.sum(),
      'num_matches': torch.tensor(edge_matches.shape[0]),
  }

  # Best-scoring candidate per source edge, over source edges that actually have
  # their gt partner among the candidates (otherwise recall is unattainable).
  num_edges = batch['face_to_vpos'].shape[0] * 3
  best_score = edge_scores.new_full((num_edges,), float('inf'))
  best_score.scatter_reduce_(
      0, query_pairs[:, 0], edge_scores, reduce='amin', include_self=True)
  is_best = edge_scores <= best_score[query_pairs[:, 0]]
  reachable = torch.zeros_like(best_score, dtype=torch.bool)
  reachable.scatter_(0, query_pairs[is_gt_pair, 0], True)
  hit = torch.zeros_like(reachable)
  hit.scatter_(0, query_pairs[is_gt_pair & is_best, 0], True)
  metrics['score_recall_at_1'] = (
      hit.sum() / reachable.sum().clamp(min=1)).float()
  metrics['gt_pair_coverage'] = (reachable.sum() / num_edges).float()

  gt_partner = gt_edge_pairs[edge_matches[:, 0], 1]
  metrics['match_recall'] = (edge_matches[:, 1] == gt_partner).float().mean()
  return metrics
