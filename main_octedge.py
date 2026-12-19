import os
import json
import trimesh
import torch
from thsolver import Solver
from octbvh.octedge import OctEdgeBVH, OctEdgeDistance
from octbvh.utils import builder, edge_utils
from octbvh.utils import utils


class OctEdgeSolver(Solver):

  def __init__(self, FLAGS, is_master=True):
    super().__init__(FLAGS, is_master)

  def get_model(self, flags):
    if flags.name == 'octedge_bvh':
      model = OctEdgeBVH(flags)
      utils.set_requires_grad(model, True)
    elif flags.name == 'octedge_distance':
      model = OctEdgeDistance(flags)
    else:
      raise ValueError(f"Unknown model type: {flags.name}")

    model.cuda(device=self.device)
    self.model_module = model
    return model

  def get_dataset(self, flags):
    return builder.build_dataset(flags)

  def batch_to_cuda(self, batch):
    if 'octree_vertex' in batch:
      batch['octree_vertex'] = batch['octree_vertex'].cuda()
    if 'octbvh' in batch:
      batch['octbvh'] = batch['octbvh'].cuda()
      octbvh = batch['octbvh']
      bboxes = {}
      tri_verts = {}
      for d in range(octbvh.bvh_depth, octbvh.depth + 1):
        bboxes[d] = torch.cat(
            [octbvh.bboxes_min[d], octbvh.bboxes_max[d]], dim=1).cuda()
        tri_verts[d] = (octbvh.tri_verts[d].reshape(-1, 9).cuda()
                        if octbvh.tri_verts[d] is not None else None)
      batch['bboxes'] = bboxes
      batch['tri_verts'] = tri_verts
    for key in ['face_to_vpos', 'face_to_vpos_clean', 'face_to_node',
                'vertex_to_node',
                'query_edge_pairs', 'gt_edge_pairs', 'gt_edge_scores']:
      if key in batch:
        batch[key] = batch[key].cuda()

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
    # self.model_inference(batch)
    # if epoch % 5 == 0:
    super().test_epoch(epoch)
  
  def eval_step(self, batch):
    return self.model_inference(batch)

  def model_inference(self, batch):
    self.batch_to_cuda(batch)
    filename = batch['filename'][0]
    if self.FLAGS.SOLVER.run != "evaluate":
      result_dir = os.path.join(self.logdir, "results", f"epoch_{batch['epoch']}", filename)
    else:
      result_dir = os.path.join(self.logdir, "results", filename)
    os.makedirs(result_dir, exist_ok=True)

    mesh, metrics = self.model_module.generate(batch)
    mesh.export(os.path.join(result_dir, 'output.obj'))

    if metrics:
      metrics_scalar = {
          k: (v.item() if torch.is_tensor(v) else v) for k, v in metrics.items()
      }
      with open(os.path.join(result_dir, 'metrics.json'), 'w') as f:
        json.dump(metrics_scalar, f, indent=2)
      summary = ' '.join(f'{k}={v:.4f}' if isinstance(v, float) else f'{k}={v}'
                         for k, v in metrics_scalar.items())
      print(f'[edge metrics] {filename}: {summary}')

    face_to_vpos = batch['face_to_vpos'].cpu()
    gt_edge_pairs = batch['gt_edge_pairs'].cpu()
    V, F = edge_utils.reconstruct_mesh_from_edges(
        face_to_vpos, gt_edge_pairs)
    gt_recon = trimesh.Trimesh(
        vertices=V.numpy(), faces=F.numpy(), process=False)
    gt_recon.export(os.path.join(result_dir, 'gt_recon.obj'))

    noisy_input = trimesh.Trimesh(
        vertices=face_to_vpos.reshape(-1, 3).numpy(),
        faces=torch.arange(face_to_vpos.shape[0] * 3).reshape(-1, 3).numpy(),
        process=False)
    noisy_input.export(os.path.join(result_dir, 'noise_input.obj'))

    if 'face_to_vpos_denoised' in batch:
      denoised_face_to_vpos = batch['face_to_vpos_denoised'].detach().cpu()
      denoised_input = trimesh.Trimesh(
          vertices=denoised_face_to_vpos.reshape(-1, 3).numpy(),
          faces=torch.arange(
              denoised_face_to_vpos.shape[0] * 3).reshape(-1, 3).numpy(),
          process=False)
      denoised_input.export(os.path.join(result_dir, 'denoised_output.obj'))

    batch['mesh'][0].export(os.path.join(result_dir, 'groundtruth.obj'))


if __name__ == '__main__':
  OctEdgeSolver.main()
