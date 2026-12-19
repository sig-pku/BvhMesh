import trimesh
import torch
import numpy as np
import torch.nn.functional as F

def scale_to_unit_cube(mesh):
  if isinstance(mesh, trimesh.Scene):
    mesh = mesh.dump().sum()

  if mesh.vertices.shape[0] == 0:
    raise ValueError("Mesh has no vertices.")

  bounds = np.asarray(mesh.bounds, dtype=np.float64)
  center = (bounds[0] + bounds[1]) / 2.0
  max_extent = float(np.max(bounds[1] - bounds[0]))
  if not np.isfinite(max_extent) or max_extent <= 0.0:
    raise ValueError("Mesh has zero or invalid extent.")

  vertices = mesh.vertices - center
  vertices *= 2.0 / max_extent

  return trimesh.Trimesh(vertices=vertices, faces=mesh.faces, process=False)

def scale_to_unit_sphere(mesh):
  if isinstance(mesh, trimesh.Scene):
    mesh = mesh.dump().sum()

  if mesh.vertices.shape[0] == 0:
    raise ValueError("Mesh has no vertices.")

  vertices = mesh.vertices - mesh.bounding_box.centroid
  radius = np.max(np.linalg.norm(vertices, axis=1))
  if not np.isfinite(radius) or radius <= 0.0:
    raise ValueError("Mesh has zero or invalid radius.")
  vertices /= radius

  return trimesh.Trimesh(vertices=vertices, faces=mesh.faces, process=False)

def set_requires_grad(model, bool):
  for p in model.parameters():
    p.requires_grad = bool

def init_weights(module):
  if isinstance(module, (torch.nn.Linear, torch.nn.Embedding)):
    module.weight.data.normal_(mean=0.0, std=0.02)
    if isinstance(module, torch.nn.Linear) and module.bias is not None:
      module.bias.data.zero_()
  elif isinstance(module, torch.nn.Parameter):
    module.data.normal_(mean=0.0, std=0.02)
  elif isinstance(module, torch.nn.LayerNorm):
    module.weight.data.fill_(1.0)
    if module.bias is not None:
      module.bias.data.zero_()


def resort_data(data, indices):
  seq = data[indices]
  return seq


def resort_inverse(seq, indices):
  data = torch.zeros_like(seq)
  data = data.scatter_(0, indices.unsqueeze(1).expand_as(seq), seq)
  return data


def octree2pos(octree, depth_list, max_depth, nempty: bool = True):
  max_scale = 2 ** (max_depth + 1)

  def rescale_pos(x, scale):
    x = x * max_scale // scale
    x += max_scale // scale // 2
    return x

  pos = {}
  for i, d in enumerate(depth_list):
    scale = 2 ** d
    x, y, z, b = octree.xyzb(d, nempty=nempty)
    x = rescale_pos(x, scale)
    y = rescale_pos(y, scale)
    z = rescale_pos(z, scale)
    pos[d] = torch.stack([x, y, z], dim=1).float()
    
  return pos
  
def sample(logits, top_k=None, top_p=None, temperature=1.0, num_samples=1):
  logits = logits / temperature
  probs = F.softmax(logits, dim=-1)

  # top-k
  if top_k is not None:
    topk, indices = torch.topk(probs, k=top_k, dim=-1)
    probs = torch.zeros(
        *probs.shape).to(probs.device).scatter_(1, indices, topk)

  # top-p
  if top_p is not None:
    sorted_probs, sorted_indices = torch.sort(probs, descending=True)
    cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

    sorted_indices_to_remove = cumulative_probs > top_p

    sorted_indices_to_remove[..., 1:] = \
        sorted_indices_to_remove[..., :-1].clone()
    sorted_indices_to_remove[..., 0] = False

    indices_to_remove = sorted_indices_to_remove.scatter(
        1, sorted_indices, sorted_indices_to_remove)
    probs[indices_to_remove] = 0

  ix = torch.multinomial(probs, num_samples)
  return ix.squeeze(1)
