import trimesh
import torch
import numpy as np


def create_box_mesh(min_corners, max_corners) -> trimesh.Trimesh:
  if isinstance(min_corners, torch.Tensor):
    min_corners = min_corners.cpu().numpy()
  if isinstance(max_corners, torch.Tensor):
    max_corners = max_corners.cpu().numpy()

  N = min_corners.shape[0]

  # 为所有包围盒生成8个顶点的坐标
  # vertex_coords 的 shape 将是 (N, 8, 3)
  # 每一行代表一个包围盒的8个顶点
  vertex_coords = np.array([
      # 0: --- (xmin, ymin, zmin)
      [min_corners[:, 0], min_corners[:, 1], min_corners[:, 2]],
      # 1: +-- (xmax, ymin, zmin)
      [max_corners[:, 0], min_corners[:, 1], min_corners[:, 2]],
      # 2: ++- (xmax, ymax, zmin)
      [max_corners[:, 0], max_corners[:, 1], min_corners[:, 2]],
      # 3: -+- (xmin, ymax, zmin)
      [min_corners[:, 0], max_corners[:, 1], min_corners[:, 2]],
      # 4: --+ (xmin, ymin, zmax)
      [min_corners[:, 0], min_corners[:, 1], max_corners[:, 2]],
      # 5: +-+ (xmax, ymin, zmax)
      [max_corners[:, 0], min_corners[:, 1], max_corners[:, 2]],
      # 6: +++ (xmax, ymax, zmax)
      [max_corners[:, 0], max_corners[:, 1], max_corners[:, 2]],
      # 7: -++ (xmin, ymax, zmax)
      [min_corners[:, 0], max_corners[:, 1], max_corners[:, 2]],
  ]).transpose(2, 0, 1)  # 转换维度以匹配期望的 (N, 8, 3)

  # 将所有顶点展平为一个列表，shape: (N * 8, 3)
  vertices = vertex_coords.reshape(N * 8, 3)

  # 4. 向量化计算面 (Faces)
  # 定义单个长方体的12个三角面片
  base_faces = np.array([
      [0, 2, 1], [0, 3, 2],  # 底面
      [4, 5, 6], [4, 6, 7],  # 顶面
      [0, 1, 5], [0, 5, 4],  # 前面
      [2, 7, 6], [2, 3, 7],  # 后面
      [0, 4, 7], [0, 7, 3],  # 左面
      [1, 6, 5], [1, 2, 6],  # 右面
  ])

  # 为每个包围盒创建偏移量
  # 第 i 个包围盒的顶点索引从 i * 8 开始
  offsets = np.arange(N) * 8

  # 使用广播将偏移量添加到基础面索引上，生成所有包围盒的面
  # offsets[:, np.newaxis, np.newaxis] -> (N, 1, 1)
  # base_faces[np.newaxis, :, :]      -> (1, 12, 3)
  # 结果 shape: (N, 12, 3)
  faces = offsets[:, np.newaxis, np.newaxis] + base_faces[np.newaxis, :, :]

  # 将所有面展平为一个列表，shape: (N * 12, 3)
  faces = faces.reshape(N * 12, 3)

  # 5. 创建 Trimesh 对象
  return trimesh.Trimesh(vertices=vertices, faces=faces, process=False)


def box_cxcyczwhd_to_xyzxyz(center, size):
  bbox_min = center - 0.5 * size
  bbox_max = center + 0.5 * size
  return bbox_min, bbox_max


def box_xyzxyz_to_cxcywhd(bbox_min, bbox_max):
  center = (bbox_min + bbox_max) / 2
  size = bbox_max - bbox_min
  return center, size

def compute_bbox_iou(pred_bmin, pred_bmax, gt_bmin, gt_bmax, eps=1e-7):
  """Compute mean 3D IoU between predicted and GT bboxes (xyzxyz format)."""
  inter_min = torch.max(pred_bmin, gt_bmin)
  inter_max = torch.min(pred_bmax, gt_bmax)
  inter_vol = torch.clamp(inter_max - inter_min, min=0).prod(dim=-1)
  pred_vol = (pred_bmax - pred_bmin).clamp(min=0).prod(dim=-1)
  gt_vol = (gt_bmax - gt_bmin).clamp(min=0).prod(dim=-1)
  union_vol = pred_vol + gt_vol - inter_vol
  valid = union_vol > eps
  iou = inter_vol[valid] / union_vol[valid]
  return iou.mean() if iou.numel() > 0 else torch.tensor(1.0, device=pred_bmin.device)


def compute_bvh_metrics(octbvh, gt_octbvh):
  """Compute global bbox and tri_vert metrics between generated and GT octbvh.

  Assumes identical octree structure (same children masks).
  Returns a dict of {metric_name: tensor_value}.
  """
  metrics = {}

  pred_gbmin, pred_gbmax, pred_gtri = octbvh.local_to_global(
      octbvh.bboxes_min, octbvh.bboxes_max, octbvh.tri_verts)
  gt_gbmin, gt_gbmax, gt_gtri = gt_octbvh.local_to_global(
      gt_octbvh.bboxes_min, gt_octbvh.bboxes_max, gt_octbvh.tri_verts)

  for d in range(gt_octbvh.bvh_depth, gt_octbvh.depth + 1):
    nempty_mask = gt_octbvh.children[d] >= 0

    if pred_gbmin[d] is not None and gt_gbmin[d] is not None:
      p_bmin = pred_gbmin[d][nempty_mask]
      p_bmax = pred_gbmax[d][nempty_mask]
      g_bmin = gt_gbmin[d][nempty_mask]
      g_bmax = gt_gbmax[d][nempty_mask]

      pred_bbox = torch.cat([p_bmin, p_bmax], dim=1)
      gt_bbox = torch.cat([g_bmin, g_bmax], dim=1)
      pred_center, pred_size = box_xyzxyz_to_cxcywhd(p_bmin, p_bmax)
      gt_center, gt_size = box_xyzxyz_to_cxcywhd(g_bmin, g_bmax)

      metrics[f'bbox_l1_{d}'] = (pred_bbox - gt_bbox).abs().mean()
      metrics[f'bbox_iou_{d}'] = compute_bbox_iou(p_bmin, p_bmax, g_bmin, g_bmax)
      metrics[f'bbox_center_l1_{d}'] = (pred_center - gt_center).abs().mean()
      metrics[f'bbox_size_l1_{d}'] = (pred_size - gt_size).abs().mean()

    if pred_gtri[d] is not None and gt_gtri[d] is not None:
      p_tri = pred_gtri[d][nempty_mask].reshape(-1, 9)
      g_tri = gt_gtri[d][nempty_mask].reshape(-1, 9)
      metrics[f'tri_l1_{d}'] = (p_tri - g_tri).abs().mean()

  return metrics


def triangle_coords_to_delta(tri_verts):
  tri_verts = tri_verts.reshape(-1, 3, 3)
  delta = tri_verts - tri_verts.mean(dim=1, keepdim=True)
  return delta

def triangle_delta_to_coords(center, delta):
  return delta.reshape(-1, 3, 3) + center.unsqueeze(1)