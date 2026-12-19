import math
import torch
import torch.nn.functional as F
import ocnn
from octbvh.utils.bvh_utils import box_xyzxyz_to_cxcywhd, box_cxcyczwhd_to_xyzxyz

def bbox_diou_loss(bboxes1, bboxes2, eps=1e-7, input_format='cxcyczwhd'):
  """
  Computes the 3D Distance-IoU (DIoU) loss.
  Assumes a batch-wise comparison between bboxes1 and bboxes2.

  Args:
      bboxes1 (torch.Tensor): Predicted bounding boxes, shape [N, 6].
                             Format is (cx, cy, cz, w, h, d).
      bboxes2 (torch.Tensor): Ground truth bounding boxes, shape [N, 6].
                             Format is (cx, cy, cz, w, h, d).
      eps (float): A small value to prevent division by zero.

  Returns:
      torch.Tensor: The mean DIoU loss over the batch.
  """
  # Note: It's better practice to apply sigmoid/exp transformations
  # before passing boxes to the loss function.
  if input_format == 'xyzxyz':
    bboxes1 = torch.cat(box_xyzxyz_to_cxcywhd(bboxes1[:, :3], bboxes1[:, 3:]), dim=1)
    bboxes2 = torch.cat(box_xyzxyz_to_cxcywhd(bboxes2[:, :3], bboxes2[:, 3:]), dim=1)

  center_x1, center_y1, center_z1 = bboxes1[:, 0], bboxes1[:, 1], bboxes1[:, 2]
  w1, h1, d1 = bboxes1[:, 3].clamp(min=eps), bboxes1[:, 4].clamp(
      min=eps), bboxes1[:, 5].clamp(min=eps)
  center_x2, center_y2, center_z2 = bboxes2[:, 0], bboxes2[:, 1], bboxes2[:, 2]
  w2, h2, d2 = bboxes2[:, 3].clamp(min=eps), bboxes2[:, 4].clamp(
      min=eps), bboxes2[:, 5].clamp(min=eps)


  # Convert center-based boxes to corner-based (x1, y1, z1, x2, y2, z2)
  b1_x1, b1_y1, b1_z1 = center_x1 - w1 / 2, center_y1 - h1 / 2, center_z1 - d1 / 2
  b1_x2, b1_y2, b1_z2 = center_x1 + w1 / 2, center_y1 + h1 / 2, center_z1 + d1 / 2
  b2_x1, b2_y1, b2_z1 = center_x2 - w2 / 2, center_y2 - h2 / 2, center_z2 - d2 / 2
  b2_x2, b2_y2, b2_z2 = center_x2 + w2 / 2, center_y2 + h2 / 2, center_z2 + d2 / 2

  # 1. Intersection Volume
  inter_l = torch.max(b1_x1, b2_x1)
  inter_r = torch.min(b1_x2, b2_x2)
  inter_t = torch.max(b1_y1, b2_y1)
  inter_b = torch.min(b1_y2, b2_y2)
  inter_f = torch.max(b1_z1, b2_z1)  # front
  inter_k = torch.min(b1_z2, b2_z2)  # back

  inter_volume = torch.clamp(inter_r - inter_l, min=0) * \
      torch.clamp(inter_b - inter_t, min=0) * \
      torch.clamp(inter_k - inter_f, min=0)

  # 2. Union Volume
  volume1 = w1 * h1 * d1
  volume2 = w2 * h2 * d2
  union_volume = volume1 + volume2 - inter_volume

  # 3. IoU
  iou = inter_volume / (union_volume + eps)

  # 4. Center Distance Penalty Term
  # Smallest Enclosing Box
  c_l = torch.min(b1_x1, b2_x1)
  c_r = torch.max(b1_x2, b2_x2)
  c_t = torch.min(b1_y1, b2_y1)
  c_b = torch.max(b1_y2, b2_y2)
  c_f = torch.min(b1_z1, b2_z1)
  c_k = torch.max(b1_z2, b2_z2)

  # Squared distance between centers
  inter_diag = (center_x2 - center_x1)**2 + (center_y2 -
                                             center_y1)**2 + (center_z2 - center_z1)**2
  # Squared diagonal of the enclosing box
  c_diag = (c_r - c_l)**2 + (c_b - c_t)**2 + (c_k - c_f)**2

  # The penalty term `u`
  u = inter_diag / (c_diag + eps)

  # 5. DIoU Calculation
  dious = iou - u

  # The loss is 1 - DIoU
  loss = 1 - dious
  return loss.mean()  # Return mean loss over the batch


def triangle_chamfer_loss(tri_verts1, tri_verts2):
  """
  Computes the Chamfer Distance loss.
  Assumes a batch-wise comparison between tri_verts1 and tri_verts2.

  Args:
      tri_verts1 (torch.Tensor): Predicted triangle vertices, shape [N, 3, 3].
      tri_verts2 (torch.Tensor): Ground truth triangle vertices, shape [N, 3, 3].
  """
  return torch.mean(torch.min(torch.cdist(tri_verts1.reshape(-1, 3, 3), tri_verts2.reshape(-1, 3, 3)), dim=-1)[0]) + torch.mean(torch.min(torch.cdist(tri_verts2.reshape(-1, 3, 3), tri_verts1.reshape(-1, 3, 3)), dim=-1)[0])


def tri_normal_loss(tri_pred: torch.Tensor, tri_gt: torch.Tensor) -> torch.Tensor:
    """L_normal = (1 / Nf) * sum_f (1 - cos(n_hat_f, n_f))."""
    tri_pred = tri_pred.reshape(-1, 3, 3)
    tri_gt = tri_gt.reshape(-1, 3, 3)
    pred_n = torch.cross(tri_pred[:, 1] - tri_pred[:, 0],
                         tri_pred[:, 2] - tri_pred[:, 0], dim=1)
    gt_n = torch.cross(tri_gt[:, 1] - tri_gt[:, 0],
                       tri_gt[:, 2] - tri_gt[:, 0], dim=1)
    return (1 - F.cosine_similarity(pred_n, gt_n, dim=1)).mean()


def tri_edge_loss(tri_pred: torch.Tensor, tri_gt: torch.Tensor) -> torch.Tensor:
    """Smooth L1 loss on per-triangle sorted edge lengths.

    Sorting along dim=1 makes the loss invariant to cyclic rotation of the
    triangle's vertex order.
    """
    tri_pred = tri_pred.reshape(-1, 3, 3)
    tri_gt = tri_gt.reshape(-1, 3, 3)
    pred_edges = torch.stack([
        torch.linalg.vector_norm(tri_pred[:, 1] - tri_pred[:, 0], dim=1),
        torch.linalg.vector_norm(tri_pred[:, 2] - tri_pred[:, 1], dim=1),
        torch.linalg.vector_norm(tri_pred[:, 0] - tri_pred[:, 2], dim=1),
    ], dim=1)
    gt_edges = torch.stack([
        torch.linalg.vector_norm(tri_gt[:, 1] - tri_gt[:, 0], dim=1),
        torch.linalg.vector_norm(tri_gt[:, 2] - tri_gt[:, 1], dim=1),
        torch.linalg.vector_norm(tri_gt[:, 0] - tri_gt[:, 2], dim=1),
    ], dim=1)
    pred_edges, _ = torch.sort(pred_edges, dim=1)
    gt_edges, _ = torch.sort(gt_edges, dim=1)
    return F.smooth_l1_loss(pred_edges, gt_edges)


def tri_area_loss(tri_pred: torch.Tensor, tri_gt: torch.Tensor) -> torch.Tensor:
    """Smooth L1 loss on per-triangle area."""
    tri_pred = tri_pred.reshape(-1, 3, 3)
    tri_gt = tri_gt.reshape(-1, 3, 3)
    pred_cross = torch.cross(tri_pred[:, 1] - tri_pred[:, 0],
                             tri_pred[:, 2] - tri_pred[:, 0], dim=1)
    gt_cross = torch.cross(tri_gt[:, 1] - tri_gt[:, 0],
                           tri_gt[:, 2] - tri_gt[:, 0], dim=1)
    pred_area = 0.5 * torch.linalg.vector_norm(pred_cross, dim=1)
    gt_area = 0.5 * torch.linalg.vector_norm(gt_cross, dim=1)
    return F.smooth_l1_loss(pred_area, gt_area)


def tri_angle_loss(tri_pred: torch.Tensor, tri_gt: torch.Tensor,
                   eps: float = 1e-8) -> torch.Tensor:
    """L_theta = (1 / Nf) * sum_f (|c_hat^0 - c^0| + |c_hat^1 - c^1|),
    where c^i is the cosine of the inner angle at vertex i."""
    tri_pred = tri_pred.reshape(-1, 3, 3)
    tri_gt = tri_gt.reshape(-1, 3, 3)

    def _cos_angles(tri):
        e01 = tri[:, 1] - tri[:, 0]
        e02 = tri[:, 2] - tri[:, 0]
        e12 = tri[:, 2] - tri[:, 1]
        c0 = F.cosine_similarity(e01, e02, dim=1, eps=eps)
        c1 = F.cosine_similarity(-e01, e12, dim=1, eps=eps)
        return c0, c1

    pred_c0, pred_c1 = _cos_angles(tri_pred)
    gt_c0, gt_c1 = _cos_angles(tri_gt)
    return ((pred_c0 - gt_c0).abs() + (pred_c1 - gt_c1).abs()).mean()


def tri_match_edge_loss(tri_verts: torch.Tensor,
                        face_to_node: torch.Tensor,
                        gt_edge_pairs: torch.Tensor,
                        octbvh, depth: int) -> torch.Tensor:
    """Pull together predicted positions of matched half-edge endpoints.

    The prediction is in parent-local coords; we convert it to global coords
    via ``octbvh.local_to_global`` so two faces under different parents are
    still comparable.

    Args:
      tri_vert_nempty: (N_nempty, 9) predicted face vertex positions in
          parent-local coords at the finest depth, indexed in nempty space.
      face_to_node:    (F,) face index -> nempty-space node index at *depth*.
      gt_edge_pairs:   (F*3, 2) (eid, partner_eid); eid = face_idx*3 + slot,
                       slot in {0,1,2} indexing edges (0-1),(1-2),(0-2).
      octbvh:          batched OctBVH whose nempty leaves correspond to faces.
    """
    valid = gt_edge_pairs[:, 0] != gt_edge_pairs[:, 1]
    pairs = gt_edge_pairs[valid]
    if pairs.numel() == 0:
        return tri_verts.new_zeros(())

    # Lift the prediction back to full (padded) space at *depth*; other depths
    # can stay as None because local_to_global only needs the bboxes at those
    # depths, which the octbvh already carries.
    tri_vert_full = ocnn.nn.octree_pad(tri_verts, octbvh, depth)
    local_tri_verts = [None] * (octbvh.depth + 1)
    local_tri_verts[depth] = tri_vert_full.reshape(-1, 3, 3)
    _, _, global_tri_verts = octbvh.local_to_global(
        octbvh.bboxes_min, octbvh.bboxes_max, local_tri_verts)

    # Gather global tri_verts for each face via the (full-space) node index.
    nempty_idx = octbvh.nempty_index(depth)
    face_to_full_node = nempty_idx[face_to_node]
    F_total = face_to_node.shape[0]
    face_verts = global_tri_verts[depth][face_to_full_node].reshape(F_total, 3, 3)
    edge_idx = torch.tensor(
        [[0, 1], [1, 2], [0, 2]], device=face_verts.device)
    edge_to_vpos = face_verts[:, edge_idx].reshape(-1, 2, 3)
    src = edge_to_vpos[pairs[:, 0]]
    tgt = edge_to_vpos[pairs[:, 1]]
    return F.mse_loss(src, tgt)


def cyclic_min_tri_loss(pred: torch.Tensor, target: torch.Tensor,
                        base: str = 'mse') -> torch.Tensor:
    """Per-triangle min over the 3 cyclic rotations of `pred`, then mean.

    pred, target: (..., 9) or (..., 3, 3). Returns a scalar.
    base: 'mse' or 'smooth_l1'.
    """
    pred = pred.reshape(-1, 3, 3)
    target = target.reshape(-1, 3, 3)
    rots = torch.stack([
        pred,
        pred[:, [1, 2, 0]],
        pred[:, [2, 0, 1]],
    ], dim=1)  # (N, 3, 3, 3)
    tgt = target.unsqueeze(1).expand_as(rots)

    if base == 'mse':
        per_elem = F.mse_loss(rots, tgt, reduction='none')
    elif base == 'smooth_l1':
        per_elem = F.smooth_l1_loss(rots, tgt, reduction='none')
    else:
        raise ValueError(f'Invalid base loss: {base}')

    per_rot = per_elem.mean(dim=(2, 3))  # (N, 3)
    min_per_tri, _ = per_rot.min(dim=1)  # (N,)
    return min_per_tri.mean()
