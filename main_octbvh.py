import os
import csv
from pathlib import Path

import numpy as np
import torch
from ocnn.octree import key2xyz
from tqdm import tqdm
from thsolver import Solver
from thsolver.config import FLAGS
from thsolver.tracker import AverageTracker
# from models.bvhgpt import BVHGPT
# from octbvh.autoregressive.bvhmar import BVHMAR
from octbvh.utils import builder, bvh_utils, mesh_utils, octree_utils
from octbvh.utils import distributed as dist_utils
from octbvh.vae.vae_transformer import BVHVAE
from octbvh.utils import utils

class BVHSolver(Solver):

  def __init__(self, FLAGS, is_master=True):
    super().__init__(FLAGS, is_master)
    self.full_depth = FLAGS.MODEL.full_depth
    self.depth = FLAGS.MODEL.depth
    self.bvh_depth = getattr(FLAGS.MODEL, 'bvh_depth', None) or self.full_depth
    self.rank = dist_utils.get_rank()
    self.shape_latent_dir = ''
    self.shape_latent_records = []
    self.shape_latent_recorded = set()

  @classmethod
  def update_configs(cls):
    FLAGS.defrost()
    FLAGS.SOLVER.inference_mode = 'visualize'
    FLAGS.SOLVER.shape_latent_root = ''
    FLAGS.SOLVER.shape_latent_name = ''
    FLAGS.SOLVER.shape_latent_resolution = 1024
    FLAGS.freeze()
  
  def get_model(self, flags):
    if flags.name == 'bvhvae_transformer':
      model = BVHVAE(flags)
    else:
      raise ValueError(f"Invalid model name: {flags.name}")
    model.cuda(device=self.device)
    utils.set_requires_grad(model, True)
    self.model_module = model
    return model

  def get_dataset(self, flags):
    return builder.build_dataset(flags)

  def batch_to_cuda(self, batch):
    batch['mode'] = self.FLAGS.SOLVER.run
    batch['octbvh'] = batch['octbvh'].cuda()
    if 'surface_octbvh' in batch:
      batch['surface_octbvh'] = batch['surface_octbvh'].cuda()
    batch['depth_list'] = self.FLAGS.MODEL.depth_list
    if 'gt_edge_pairs' in batch:
      batch['gt_edge_pairs'] = batch['gt_edge_pairs'].cuda()
      batch['face_to_node'] = batch['face_to_node'].cuda()
    splits = {}
    bboxes = {}
    tri_verts = {}
    octbvh = batch['octbvh']
    for d in batch['depth_list']:
      splits[d] = (octbvh.children[d] >= 0).long()
      bboxes[d] = torch.cat([octbvh.bboxes_min[d], octbvh.bboxes_max[d]], dim=1).cuda()
      tri_verts[d] = octbvh.tri_verts[d].reshape(-1, 9).cuda() if octbvh.tri_verts[d] is not None else None

    batch['splits'] = splits
    batch['bboxes'] = bboxes
    batch['tri_verts'] = tri_verts

  def get_weighted_loss(self, output):
    default_weight = self.FLAGS.LOSS.default
    loss_weights = self.FLAGS.LOSS.weights

    losses = []
    for key, val in output.items():
      if 'loss' not in key:
        continue
      weight = default_weight
      for pattern, w in loss_weights.items():
        if pattern in key:
          weight = w
          break
      output[key] = val * weight
      losses.append(output[key])
    return losses

  def model_forward(self, batch):
    self.batch_to_cuda(batch)
    output = self.model(batch)

    losses = self.get_weighted_loss(output)
    output['loss'] = torch.sum(torch.stack(losses))
    if output['loss'].isnan().any():
      raise ValueError("Loss is NaN")
    return output

  def train_step(self, batch):
    output = self.model_forward(batch)
    output = {'train/' + key: val for key, val in output.items()}
    return output

  def test_step(self, batch):
    with torch.no_grad():
      output = self.model_forward(batch)
    output = {'test/' + key: val for key, val in output.items()}
    return output
  
  def test_epoch(self, epoch):
    batch = next(self.test_iter)
    batch['epoch'] = epoch
    self.model_inference(batch, visualize=True)
    # if epoch % 5 == 0:
    super().test_epoch(epoch)
  
  def eval_step(self, batch):
    return self.model_inference(batch, visualize=True)

  def evaluate(self):
    self.manual_seed()
    self.config_model()
    self.configure_log(set_writer=False)
    self.config_dataloader(disable_train_data=True)
    self.load_checkpoint()
    self.configure_inference()
    for epoch in tqdm(range(self.FLAGS.SOLVER.eval_epoch), ncols=80):
      self.eval_epoch(epoch)
    self.finalize_inference()

  def configure_inference(self):
    if self.FLAGS.SOLVER.inference_mode != 'shape_latent':
      return
    if self.FLAGS.SOLVER.run != 'evaluate':
      raise ValueError('shape_latent inference mode requires SOLVER.run evaluate')
    if not self.FLAGS.SOLVER.shape_latent_root:
      raise ValueError('SOLVER.shape_latent_root must be set for shape_latent inference mode')

    latent_name = self.FLAGS.SOLVER.shape_latent_name or self.default_shape_latent_name()
    self.shape_latent_dir = os.path.join(
        self.FLAGS.SOLVER.shape_latent_root, 'shape_latents', latent_name)
    os.makedirs(os.path.join(self.shape_latent_dir, 'new_records'), exist_ok=True)

  def default_shape_latent_name(self):
    ckpt = self.FLAGS.SOLVER.ckpt
    ckpt_name = Path(ckpt).stem if ckpt else 'latest'
    return f'octbvh_{Path(self.logdir).name}_{ckpt_name}_{self.FLAGS.SOLVER.shape_latent_resolution}'

  @staticmethod
  def shape_latent_columns():
    return ['sha256', 'shape_latent_encoded', 'shape_latent_tokens']

  @staticmethod
  def octbvh_to_sparse_coords(octbvh, depth: int):
    keys = octbvh.key(depth, nempty=True)
    x, y, z, _ = key2xyz(keys, depth)
    return torch.stack([x, y, z], dim=1)

  def record_shape_latent(self, sha256: str, tokens: int):
    if sha256 in self.shape_latent_recorded:
      return
    self.shape_latent_records.append({
        'sha256': sha256,
        'shape_latent_encoded': True,
        'shape_latent_tokens': tokens,
    })
    self.shape_latent_recorded.add(sha256)

  def record_existing_shape_latent(self, sha256: str, latent_path: str):
    with np.load(latent_path) as pack:
      self.record_shape_latent(sha256, pack['coords'].shape[0])

  def save_shape_latent_pack(self, sha256: str, feats: torch.Tensor, coords: torch.Tensor):
    assert torch.isfinite(feats).all().item(), f'Non-finite latent feats for {sha256}'
    assert (coords.min() >= 0).item() and (coords.max() < 256).item(), f'coords out of uint8 range for {sha256}'
    pack = {
        'feats': feats.detach().cpu().numpy().astype(np.float32),
        'coords': coords.detach().cpu().numpy().astype(np.uint8),
    }
    latent_path = os.path.join(self.shape_latent_dir, f'{sha256}.npz')
    tmp_path = f'{latent_path}.rank{self.rank}.tmp.npz'
    np.savez_compressed(tmp_path, **pack)
    os.replace(tmp_path, latent_path)
    self.record_shape_latent(sha256, pack['coords'].shape[0])

  def export_shape_latents(self, batch):
    if not self.shape_latent_dir:
      self.configure_inference()

    filenames = batch['filename']
    missing = []
    for filename in filenames:
      sha256 = os.path.basename(filename)
      latent_path = os.path.join(self.shape_latent_dir, f'{sha256}.npz')
      if os.path.exists(latent_path):
        self.record_existing_shape_latent(sha256, latent_path)
      else:
        missing.append(sha256)

    if not missing:
      return {}

    self.batch_to_cuda(batch)
    octbvh = batch['octbvh']
    with torch.no_grad():
      z_dict, _ = self.model_module.extract_code(octbvh, batch, training=False)

    code_depth = self.FLAGS.MODEL.VAE.code_depth
    feats = z_dict[code_depth]
    latent_octbvh = (self.model_module.get_latent_octree(batch)
                     if hasattr(self.model_module, 'get_latent_octree') else octbvh)
    coords = self.octbvh_to_sparse_coords(latent_octbvh, code_depth).to(feats.device)
    batch_id = latent_octbvh.batch_id(code_depth, nempty=True).to(feats.device)
    assert feats.shape[0] == coords.shape[0], f'Shape mismatch: {feats.shape[0]} vs {coords.shape[0]}'

    for i, filename in enumerate(filenames):
      sha256 = os.path.basename(filename)
      latent_path = os.path.join(self.shape_latent_dir, f'{sha256}.npz')
      if os.path.exists(latent_path):
        self.record_existing_shape_latent(sha256, latent_path)
        continue

      mask = batch_id == i
      feats_i = feats[mask]
      coords_i = coords[mask]
      assert feats_i.shape[0] == coords_i.shape[0], (
          f'Shape mismatch for {sha256}: {feats_i.shape[0]} vs {coords_i.shape[0]}')
      self.save_shape_latent_pack(sha256, feats_i, coords_i)

    return {}

  def finalize_inference(self):
    if self.FLAGS.SOLVER.inference_mode != 'shape_latent':
      return
    self.write_shape_latent_part()

  def write_shape_latent_part(self):
    columns = self.shape_latent_columns()
    path = os.path.join(self.shape_latent_dir, 'new_records', f'part_{self.rank}.csv')
    with open(path, 'w', newline='') as f:
      writer = csv.DictWriter(f, fieldnames=columns)
      writer.writeheader()
      writer.writerows(self.shape_latent_records)

  def model_inference(self, batch, visualize=True):
    if self.FLAGS.SOLVER.inference_mode == 'shape_latent':
      return self.export_shape_latents(batch)
    if self.FLAGS.SOLVER.inference_mode != 'visualize':
      raise ValueError(f'Invalid inference mode: {self.FLAGS.SOLVER.inference_mode}')

    self.batch_to_cuda(batch)
    gt_octbvh = batch['octbvh']
    with torch.no_grad():
      octbvh = self.model_module.generate(batch)
    
    # compute bbox and tri_vert comparison metrics
    # metrics = bvh_utils.compute_bvh_metrics(octbvh, gt_octbvh)
    # output = {'eval/' + k: v for k, v in metrics.items()}
    output = {}

    if visualize:
      filename = batch['filename'][0]
      result_dir = os.path.join(self.logdir, "results")
      # gt_dir = os.path.join(self.logdir, "groundtruth")
      if self.FLAGS.SOLVER.run != "evaluate":
        result_dir = os.path.join(result_dir, f"epoch_{batch['epoch']}")
        # gt_dir = os.path.join(gt_dir, f"epoch_{batch['epoch']}")

      for d in range(self.bvh_depth + 1, self.depth + 1):
        octree_utils.export_octree(octbvh, d, os.path.join(result_dir, "octree", filename), d)
        # octree_utils.export_octree(gt_octbvh, d, os.path.join(gt_dir, "octree", filename), d)

      for d in range(self.bvh_depth, self.depth + 1):
        octbvh.visualize_bvh(d, os.path.join(result_dir, "bvh", filename), d)
        # gt_octbvh.visualize_bvh(d, os.path.join(gt_dir, "bvh", filename), d)

    return output


if __name__ == '__main__':
  BVHSolver.main()
