import argparse
import importlib.util
import json
from pathlib import Path
import sys
import types

import numpy as np
from PIL import Image
from scipy import linalg
import torch
import torch.nn.functional as F
from torchvision.models import Inception_V3_Weights, inception_v3
from tqdm import tqdm
import trimesh
import utils3d

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
  sys.path.append(str(REPO_ROOT))


def install_optional_trellis_stubs() -> None:
  if importlib.util.find_spec("cumesh") is None:
    sys.modules["cumesh"] = types.ModuleType("cumesh")

  if (
      importlib.util.find_spec("flex_gemm") is None or
      importlib.util.find_spec("flex_gemm.ops") is None or
      importlib.util.find_spec("flex_gemm.ops.grid_sample") is None):
    flex_gemm = types.ModuleType("flex_gemm")
    ops = types.ModuleType("flex_gemm.ops")
    grid_sample = types.ModuleType("flex_gemm.ops.grid_sample")

    def grid_sample_3d(*args, **kwargs):
      raise ModuleNotFoundError("flex_gemm is required for voxel attribute rendering.")

    grid_sample.grid_sample_3d = grid_sample_3d
    flex_gemm.ops = ops
    ops.grid_sample = grid_sample
    sys.modules["flex_gemm"] = flex_gemm
    sys.modules["flex_gemm.ops"] = ops
    sys.modules["flex_gemm.ops.grid_sample"] = grid_sample


install_optional_trellis_stubs()

import open_clip

from tools.metrics.ulip import ULIP_CONFIGS, build_ulip, resolve_ulip_ckpt
from tools.metrics.ulip import resolve_clip_ckpt as resolve_ulip_clip_ckpt
from tools.metrics.uni3d import UNI3D_CONFIGS, build_uni3d, resolve_uni3d_ckpt
from tools.metrics.uni3d import resolve_clip_ckpt as resolve_uni3d_clip_ckpt
from octbvh.utils import mesh_utils
from octbvh.utils.utils import scale_to_unit_sphere
from trellis2.renderers import MeshRenderer
from trellis2.representations import Mesh

METRIC_CHOICES = ("normal_fid", "uni3d_sim", "ulip_sim")


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(
      description="Compute image-conditioned mesh generation metrics: normal-map FID "
                  "(nvdiffrast renders + Inception features), plus Uni3D-Sim and "
                  "ULIP-Sim (cosine similarity between the point embedding of the "
                  "predicted mesh and the CLIP embedding of the conditioning image).")
  parser.add_argument(
      "--metrics",
      type=str,
      nargs="+",
      choices=METRIC_CHOICES,
      default=list(METRIC_CHOICES),
      help="Which metrics to compute.")
  parser.add_argument(
      "--filelist",
      type=Path,
      default=Path("data/Objaverse/filelist/Toys4k.txt"),
      help="Filelist whose entries follow the dataset token format, e.g. Toys4k/<uid>.")
  parser.add_argument(
      "--gt-template",
      type=str,
      default="data/Objaverse/%s/mesh_dumps/%s.pickle",
      help="Ground-truth mesh path template aligned with filelist tokens.")
  parser.add_argument(
      "--pred-template",
      type=str,
      required=True,
      help="Predicted mesh path template. Supports one %%s for uid or one %%s per token part.")
  parser.add_argument(
      "--limit",
      type=int,
      default=None,
      help="Only evaluate the first N filelist entries.")
  parser.add_argument(
      "--gt-rotation",
      type=float,
      nargs=3,
      default=[0.0, 0.0, 0.0],
      metavar=("RX", "RY", "RZ"),
      help="Euler rotation in degrees applied to GT meshes before normalization.")
  parser.add_argument(
      "--pred-rotation",
      type=float,
      nargs=3,
      default=[0.0, 0.0, 0.0],
      metavar=("RX", "RY", "RZ"),
      help="Euler rotation in degrees applied to predicted meshes before normalization.")
  parser.add_argument(
      "--resolution",
      type=int,
      default=512,
      help="Normal-map render resolution.")
  parser.add_argument(
      "--batch-size",
      type=int,
      default=32,
      help="Batch size for Inception feature extraction.")
  parser.add_argument(
      "--device",
      type=str,
      default="cuda:0",
      help="CUDA device used for nvdiffrast rendering, Inception features, and Uni3D.")
  parser.add_argument(
      "--seed",
      type=int,
      default=0,
      help="Random seed for the surface sampling feeding Uni3D.")
  parser.add_argument(
      "--cond-image-dir-template",
      type=str,
      default="data/Objaverse/%s/renders_cond/%s",
      help="Directory template holding the conditioning renders, aligned with filelist tokens.")
  parser.add_argument(
      "--cond-view",
      type=int,
      default=5,
      help="Conditioning view index. Must match the view used at inference time, otherwise "
           "Uni3D-Sim scores the prediction against the wrong image.")
  parser.add_argument(
      "--uni3d-model",
      type=str,
      default="uni3d-g",
      choices=sorted(UNI3D_CONFIGS),
      help="Uni3D model size.")
  parser.add_argument(
      "--uni3d-ckpt",
      type=Path,
      default=None,
      help="Uni3D checkpoint path. Downloaded from the Hub when omitted.")
  parser.add_argument(
      "--uni3d-clip-model",
      type=str,
      default="EVA02-E-14-plus",
      help="open_clip architecture providing the image tower Uni3D is aligned to.")
  parser.add_argument(
      "--uni3d-clip-ckpt",
      type=Path,
      default=None,
      help="open_clip checkpoint path. Downloaded from the Hub when omitted.")
  parser.add_argument(
      "--ulip-model",
      type=str,
      default="ulip2-pointbert-10k-xyzrgb",
      choices=sorted(ULIP_CONFIGS),
      help="ULIP model variant.")
  parser.add_argument(
      "--ulip-ckpt",
      type=Path,
      default=None,
      help="ULIP checkpoint path. Downloaded from the Hub dataset repo when omitted.")
  parser.add_argument(
      "--ulip-clip-ckpt",
      type=Path,
      default=None,
      help="open_clip ViT-bigG-14 checkpoint path. Downloaded from the Hub when omitted.")
  parser.add_argument(
      "--num-points",
      type=int,
      default=10000,
      help="Surface points sampled from the predicted mesh. Both Uni3D and ULIP-2 were "
           "trained and evaluated at 10k points.")
  parser.add_argument(
      "--point-color",
      type=float,
      default=0.4,
      help="Constant color assigned to every sampled point. Both Uni3D and ULIP-2 use "
           "0.4 for uncolored inputs.")
  parser.add_argument(
      "--encoder-dtype",
      type=str,
      default="float16",
      choices=("float32", "float16", "bfloat16"),
      help="Inference dtype for the point and CLIP towers.")
  parser.add_argument(
      "--max-render-faces",
      type=int,
      default=8_000_000,
      help="Meshes above this face count are decimated before rasterization only. "
           "nvdiffrast fails unrecoverably near 2^24 triangles. Reported face counts "
           "and the similarity metrics always use the original mesh.")
  parser.add_argument(
      "--output-json",
      type=Path,
      default=None,
      help="Optional path to save summary, skipped items, and per-item results.")
  parser.add_argument(
      "--save-renders-dir",
      type=Path,
      default=None,
      help="Optional directory to save rendered normal maps for inspection.")
  return parser.parse_args()


def read_filelist(path: Path, limit: int | None) -> list[str]:
  tokens = []
  with path.open("r") as f:
    for line in f:
      token = line.strip()
      if not token or token.startswith("#"):
        continue
      tokens.append(token)
      if limit is not None and len(tokens) >= limit:
        break
  return tokens


def token_to_uid(token: str) -> str:
  return token.split("/")[-1]


def token_to_path(token: str, template: str) -> Path:
  parts = tuple(token.split("/"))
  uid = token_to_uid(token)
  num_placeholders = template.count("%s")
  if num_placeholders == 1:
    return Path(template % uid)
  if num_placeholders == len(parts):
    return Path(template % parts)
  raise ValueError(f"Unsupported template format: {template}")


def ensure_mesh(mesh: trimesh.Trimesh | trimesh.Scene) -> trimesh.Trimesh:
  if isinstance(mesh, trimesh.Scene):
    mesh = mesh.dump(concatenate=True)
  if not isinstance(mesh, trimesh.Trimesh):
    raise TypeError(f"Unsupported mesh type: {type(mesh)}")
  if mesh.vertices.shape[0] == 0:
    raise ValueError("Mesh has no vertices.")
  if mesh.faces.shape[0] == 0:
    raise ValueError("Mesh has no faces.")
  return mesh


def load_mesh(path: Path) -> trimesh.Trimesh:
  if path.suffix == ".pickle":
    mesh = mesh_utils.load_mesh_dump(str(path))
  else:
    mesh = trimesh.load(path, force="mesh", process=False)
  return ensure_mesh(mesh)


def preprocess_mesh(mesh: trimesh.Trimesh, rotation_deg: list[float]) -> trimesh.Trimesh:
  mesh = mesh.copy()
  mesh = mesh_utils.rotate_mesh(mesh, rotation_deg)
  mesh = scale_to_unit_sphere(mesh)
  return ensure_mesh(mesh)


def to_trellis_mesh(mesh: trimesh.Trimesh, device: torch.device) -> Mesh:
  vertices = torch.from_numpy(np.asarray(mesh.vertices)).float().to(device)
  faces = torch.from_numpy(np.asarray(mesh.faces)).int().to(device)
  return Mesh(vertices, faces)


def resolve_device(device_name: str) -> torch.device:
  device = torch.device(device_name)
  if device.type != "cuda":
    raise ValueError("Normal-map rendering and the Uni3D towers require a CUDA device.")
  if device.index is not None:
    torch.cuda.set_device(device.index)
  return torch.device(f"cuda:{torch.cuda.current_device()}")


def make_cameras(device: torch.device) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
  yaws = torch.linspace(0, 2 * np.pi, 5, device=device)[:-1]
  pitch = torch.deg2rad(torch.tensor(20.0, device=device))
  radius = 3.0
  fov = torch.deg2rad(torch.tensor(45.0, device=device))
  extrinsics = []
  intrinsics = []

  for yaw in yaws:
    origin = torch.stack([
        torch.sin(yaw) * torch.cos(pitch),
        torch.cos(yaw) * torch.cos(pitch),
        torch.sin(pitch),
    ]) * radius
    extrinsics.append(utils3d.torch.extrinsics_look_at(
        origin,
        torch.tensor([0.0, 0.0, 0.0], device=device),
        torch.tensor([0.0, 0.0, 1.0], device=device)))
    intrinsics.append(utils3d.torch.intrinsics_from_fov_xy(fov, fov))

  return extrinsics, intrinsics


def render_normal_images(
    mesh: trimesh.Trimesh,
    renderer: MeshRenderer,
    extrinsics: list[torch.Tensor],
    intrinsics: list[torch.Tensor],
    device: torch.device) -> torch.Tensor:
  trellis_mesh = to_trellis_mesh(mesh, device)
  images = []
  with torch.inference_mode():
    for extr, intr in zip(extrinsics, intrinsics):
      rendered = renderer.render(
          trellis_mesh,
          extr,
          intr,
          return_types=["normal", "mask"])
      image = rendered["normal"] * rendered["mask"].unsqueeze(0)
      images.append(image.clamp(0.0, 1.0))
  return torch.stack(images, dim=0)


class InceptionFeatures:

  def __init__(self, device: torch.device):
    weights = Inception_V3_Weights.IMAGENET1K_V1
    self.model = inception_v3(
        weights=weights,
        progress=True,
        transform_input=False)
    self.model.fc = torch.nn.Identity()
    self.model.to(device)
    self.model.eval()
    self.device = device
    self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

  def __call__(self, images: torch.Tensor, batch_size: int) -> np.ndarray:
    features = []
    with torch.inference_mode():
      for chunk in images.split(batch_size):
        chunk = chunk.to(self.device)
        if chunk.shape[-2:] != (299, 299):
          chunk = F.interpolate(
              chunk,
              size=(299, 299),
              mode="bilinear",
              align_corners=False,
              antialias=True)
        chunk = (chunk - self.mean) / self.std
        feature = self.model(chunk)
        features.append(feature.detach().cpu().double().numpy())
    return np.concatenate(features, axis=0)


def calculate_fid(real_features: np.ndarray, fake_features: np.ndarray, eps: float = 1e-6) -> float:
  mu_real = np.mean(real_features, axis=0)
  mu_fake = np.mean(fake_features, axis=0)
  sigma_real = np.cov(real_features, rowvar=False)
  sigma_fake = np.cov(fake_features, rowvar=False)

  diff = mu_real - mu_fake
  covmean = linalg.sqrtm(sigma_real @ sigma_fake)
  if not np.isfinite(covmean).all():
    offset = np.eye(sigma_real.shape[0]) * eps
    covmean = linalg.sqrtm((sigma_real + offset) @ (sigma_fake + offset))
  if np.iscomplexobj(covmean):
    covmean = covmean.real

  fid = diff.dot(diff) + np.trace(sigma_real + sigma_fake - 2.0 * covmean)
  return float(fid)


def resolve_cond_image_path(token: str, dir_template: str, view: int) -> Path | None:
  """Locate the conditioning render for a token, or None when it is absent.

  Mirrors ``tools/run_image_to_octmesh.py``: a ``transforms.json`` manifest wins
  when present, otherwise the flat ``<view>.png`` naming is used.
  """
  renders_dir = token_to_path(token, dir_template)
  metadata_path = renders_dir / "transforms.json"
  if metadata_path.exists():
    with metadata_path.open("r") as f:
      metadata = json.load(f)
    frames = metadata["frames"]
    path = renders_dir / frames[view % len(frames)]["file_path"]
  else:
    path = renders_dir / f"{view:03d}.png"
  return path if path.exists() else None


def load_cond_image(path: Path) -> Image.Image:
  """Load a conditioning render as RGB, compositing any alpha onto white."""
  image = Image.open(path)
  if image.mode in ("RGBA", "LA"):
    background = Image.new("RGB", image.size, (255, 255, 255))
    background.paste(image, mask=image.split()[-1])
    return background
  return image.convert("RGB")


def sample_pointcloud(
    mesh: trimesh.Trimesh,
    num_points: int,
    color: float,
    seed: int) -> np.ndarray:
  """Sample a unit-sphere-normalized colored point cloud of shape (num_points, 6).

  Matches the convention both Uni3D and ULIP-2 use for uncolored inputs: center
  by the centroid, divide by the max L2 norm, and fill the color channels with a
  constant. trimesh samples from the global numpy RNG, so the seed is set per
  item to keep the metrics reproducible across runs.
  """
  np.random.seed(seed)
  points, _ = trimesh.sample.sample_surface(mesh, num_points)
  points = np.asarray(points, dtype=np.float32)
  points -= points.mean(axis=0)
  scale = np.linalg.norm(points, axis=1).max()
  if scale > 0:
    points /= scale
  colors = np.full_like(points, color)
  return np.concatenate([points, colors], axis=1)


class JointEmbeddingSimilarity:
  """A point-cloud tower plus the open_clip image tower it was aligned to.

  Uni3D-Sim and ULIP-Sim are the same measurement against different pretrained
  pairs, so both are served by this wrapper. Towers stay resident for the whole
  run: reloading them per item would dominate the runtime.
  """

  def __init__(
      self,
      point_model: torch.nn.Module,
      clip_model_name: str,
      clip_ckpt_path: Path,
      device: torch.device,
      dtype: torch.dtype,
      info: dict):
    self.device = device
    self.dtype = dtype
    self.model = point_model
    self.clip_model_name = clip_model_name
    self.clip_ckpt_path = clip_ckpt_path
    self.info = info

    clip, _, preprocess = open_clip.create_model_and_transforms(
        clip_model_name, pretrained=str(clip_ckpt_path))
    self.clip = clip.to(device=device, dtype=dtype).eval()
    self.preprocess = preprocess

  def encode_pointcloud(self, points: np.ndarray) -> torch.Tensor:
    """Embed a (N, 6) point cloud into the L2-normalized joint space."""
    tensor = torch.from_numpy(points).unsqueeze(0).to(self.device, self.dtype)
    with torch.inference_mode():
      embedding = self.model.encode_pc(tensor)
    return F.normalize(embedding.float(), dim=-1)

  def encode_image(self, image: Image.Image) -> torch.Tensor:
    """Embed a PIL image into the L2-normalized joint space."""
    tensor = self.preprocess(image).unsqueeze(0).to(self.device, self.dtype)
    with torch.inference_mode():
      embedding = self.clip.encode_image(tensor)
    return F.normalize(embedding.float(), dim=-1)

  def similarity(self, points: np.ndarray, image: Image.Image) -> float:
    """Cosine similarity between a point cloud and a conditioning image."""
    return float(self.encode_pointcloud(points) @ self.encode_image(image).T)

  def describe(self) -> dict:
    return {
        **self.info,
        "clip_model": self.clip_model_name,
        "clip_ckpt": str(self.clip_ckpt_path),
    }


def build_uni3d_similarity(
    args: argparse.Namespace,
    device: torch.device,
    dtype: torch.dtype) -> JointEmbeddingSimilarity:
  """Assemble the Uni3D point tower and its EVA-CLIP image tower."""
  config = UNI3D_CONFIGS[args.uni3d_model]
  ckpt_path = resolve_uni3d_ckpt(config, args.uni3d_ckpt)
  model, report = build_uni3d(config, ckpt_path, device, dtype)
  return JointEmbeddingSimilarity(
      point_model=model,
      clip_model_name=args.uni3d_clip_model,
      clip_ckpt_path=resolve_uni3d_clip_ckpt(args.uni3d_clip_ckpt),
      device=device,
      dtype=dtype,
      info={
          "model": config.name,
          "ckpt": str(ckpt_path),
          "embed_dim": config.embed_dim,
          "state_dict_report": report,
      })


def build_ulip_similarity(
    args: argparse.Namespace,
    device: torch.device,
    dtype: torch.dtype) -> JointEmbeddingSimilarity:
  """Assemble the ULIP-2 PointBERT tower and its ViT-bigG-14 image tower."""
  config = ULIP_CONFIGS[args.ulip_model]
  ckpt_path = resolve_ulip_ckpt(config, args.ulip_ckpt)
  model, report = build_ulip(config, ckpt_path, device, dtype)
  return JointEmbeddingSimilarity(
      point_model=model,
      clip_model_name=config.clip_model,
      clip_ckpt_path=resolve_ulip_clip_ckpt(args.ulip_clip_ckpt),
      device=device,
      dtype=dtype,
      info={
          "model": config.name,
          "ckpt": str(ckpt_path),
          "embed_dim": config.embed_dim,
          "state_dict_report": report,
      })


def summarize_metric(values: list[float], metric: str) -> dict[str, float | None]:
  """Aggregate per-item metric values into mean/median/std/min/max."""
  if not values:
    return {f"{metric}_{stat}": None for stat in ("mean", "median", "std", "min", "max")}
  array = np.asarray(values, dtype=np.float64)
  return {
      f"{metric}_mean": float(array.mean()),
      f"{metric}_median": float(np.median(array)),
      f"{metric}_std": float(array.std()),
      f"{metric}_min": float(array.min()),
      f"{metric}_max": float(array.max()),
  }


def decimate_for_render(mesh: trimesh.Trimesh, max_faces: int) -> tuple[trimesh.Trimesh, bool]:
  """Reduce ``mesh`` below ``max_faces`` for rasterization only.

  nvdiffrast raises an unrecoverable CUDA error (code 700) above roughly 2^24
  triangles, and that error poisons the CUDA context for the rest of the
  process, so oversized meshes must be shrunk before they reach the rasterizer
  rather than caught afterwards. Vertex clustering is used instead of quadric
  decimation because it is ~17x faster and the result only has to survive a
  512px render, where the original tessellation is far finer than a pixel.

  Returns the mesh to render and whether decimation was applied. The caller must
  keep reporting face counts from the original mesh.
  """
  if len(mesh.faces) <= max_faces:
    return mesh, False

  import open3d as o3d
  vertices = np.asarray(mesh.vertices)
  extent = float((vertices.max(axis=0) - vertices.min(axis=0)).max())
  source = o3d.geometry.TriangleMesh(
      o3d.utility.Vector3dVector(vertices),
      o3d.utility.Vector3iVector(np.asarray(mesh.faces)))

  for divisor in (1024, 768, 512, 384, 256, 128):
    reduced = source.simplify_vertex_clustering(
        voxel_size=extent / divisor,
        contraction=o3d.geometry.SimplificationContraction.Average)
    if len(reduced.triangles) <= max_faces:
      return trimesh.Trimesh(
          vertices=np.asarray(reduced.vertices),
          faces=np.asarray(reduced.triangles),
          process=False), True

  raise ValueError(
      f"Could not reduce a {len(mesh.faces)}-face mesh below {max_faces} faces.")


def save_normal_images(images: torch.Tensor, output_dir: Path, uid: str) -> None:
  output_dir.mkdir(parents=True, exist_ok=True)
  for index, image in enumerate(images):
    array = image.detach().cpu().permute(1, 2, 0).numpy()
    array = np.clip(array * 255.0, 0.0, 255.0).astype(np.uint8)
    Image.fromarray(array).save(output_dir / f"{uid}_view{index:02d}.png")


def write_json(path: Path, payload: dict) -> None:
  path.parent.mkdir(parents=True, exist_ok=True)
  with path.open("w") as f:
    json.dump(payload, f, indent=2)


def main() -> None:
  args = parse_args()
  want_fid = "normal_fid" in args.metrics
  embedding_metrics = [name for name in ("uni3d_sim", "ulip_sim") if name in args.metrics]
  want_embedding = bool(embedding_metrics)
  device = resolve_device(args.device)
  tokens = read_filelist(args.filelist, args.limit)

  renderer = None
  inception = None
  extrinsics, intrinsics = None, None
  if want_fid:
    renderer = MeshRenderer(
        rendering_options={
            "resolution": args.resolution,
            "near": 0.1,
            "far": 10.0,
            "ssaa": 2,
            "antialias": True,
        },
        device=str(device))
    extrinsics, intrinsics = make_cameras(device)
    inception = InceptionFeatures(device)

  dtype = getattr(torch, args.encoder_dtype)
  builders = {
      "uni3d_sim": build_uni3d_similarity,
      "ulip_sim": build_ulip_similarity,
  }
  scorers = {name: builders[name](args, device, dtype) for name in embedding_metrics}

  real_features = []
  fake_features = []
  results = []
  num_decimated = 0
  skipped = {
      "missing_gt": [],
      "missing_pred": [],
      "failed": [],
      "missing_cond_image": [],
      "embedding_failed": [],
  }

  iterator = tqdm(tokens, desc="Image-cond metrics", ncols=100)
  for index, token in enumerate(iterator):
    uid = token_to_uid(token)
    gt_path = token_to_path(token, args.gt_template)
    pred_path = token_to_path(token, args.pred_template)

    # The GT mesh is only the FID reference; the embedding metrics score the
    # prediction against the conditioning image and never touch it.
    if want_fid and not gt_path.exists():
      skipped["missing_gt"].append({"token": token, "path": str(gt_path)})
      continue
    if not pred_path.exists():
      skipped["missing_pred"].append({"token": token, "path": str(pred_path)})
      continue

    gt_mesh = None
    try:
      pred_mesh = preprocess_mesh(load_mesh(pred_path), args.pred_rotation)
      if want_fid:
        gt_mesh = preprocess_mesh(load_mesh(gt_path), args.gt_rotation)
        # Decimation applies to the render only; pred_faces below stays exact.
        gt_render, gt_cut = decimate_for_render(gt_mesh, args.max_render_faces)
        pred_render, pred_cut = decimate_for_render(pred_mesh, args.max_render_faces)
        num_decimated += int(gt_cut) + int(pred_cut)
        gt_images = render_normal_images(gt_render, renderer, extrinsics, intrinsics, device)
        pred_images = render_normal_images(pred_render, renderer, extrinsics, intrinsics, device)
        real_features.append(inception(gt_images, args.batch_size))
        fake_features.append(inception(pred_images, args.batch_size))
    except Exception as exc:
      skipped["failed"].append({
          "token": token,
          "gt_path": str(gt_path),
          "pred_path": str(pred_path),
          "error": repr(exc),
      })
      continue

    if want_fid and args.save_renders_dir is not None:
      save_normal_images(gt_images, args.save_renders_dir / "gt", uid)
      save_normal_images(pred_images, args.save_renders_dir / "pred", uid)

    cond_image_path = None
    scores = {name: None for name in embedding_metrics}
    if want_embedding:
      cond_image_path = resolve_cond_image_path(
          token, args.cond_image_dir_template, args.cond_view)
      if cond_image_path is None:
        skipped["missing_cond_image"].append({
            "token": token,
            "dir": str(token_to_path(token, args.cond_image_dir_template)),
            "view": args.cond_view,
        })
      else:
        # One point cloud and one image feed every scorer, so the metrics are
        # always computed on identical inputs.
        try:
          points = sample_pointcloud(
              pred_mesh, args.num_points, args.point_color, args.seed + index)
          cond_image = load_cond_image(cond_image_path)
          for name, scorer in scorers.items():
            scores[name] = scorer.similarity(points, cond_image)
        except Exception as exc:
          skipped["embedding_failed"].append({"token": token, "error": repr(exc)})

    results.append({
        "token": token,
        "uid": uid,
        "gt_path": str(gt_path),
        "pred_path": str(pred_path),
        "gt_vertices": int(gt_mesh.vertices.shape[0]) if gt_mesh is not None else None,
        "gt_faces": int(gt_mesh.faces.shape[0]) if gt_mesh is not None else None,
        "pred_vertices": int(pred_mesh.vertices.shape[0]),
        "pred_faces": int(pred_mesh.faces.shape[0]),
        "cond_image_path": str(cond_image_path) if cond_image_path is not None else None,
        **scores,
    })
    iterator.set_postfix(evaluated=len(results))

  if not results:
    raise RuntimeError("No evaluable meshes were found.")

  summary = {
      "metrics": list(args.metrics),
      "num_requested": len(tokens),
      "num_evaluated_pairs": len(results),
      "filelist": str(args.filelist),
      "gt_template": args.gt_template,
      "pred_template": args.pred_template,
      "gt_rotation": [float(x) for x in args.gt_rotation],
      "pred_rotation": [float(x) for x in args.pred_rotation],
  }

  if want_fid:
    real_features = np.concatenate(real_features, axis=0)
    fake_features = np.concatenate(fake_features, axis=0)
    summary.update({
        "fid": calculate_fid(real_features, fake_features),
        "num_views": 4,
        "num_images_per_domain": int(real_features.shape[0]),
        "feature_dim": int(real_features.shape[1]),
        "max_render_faces": args.max_render_faces,
        "num_meshes_decimated_for_render": num_decimated,
        "render": {
            "resolution": args.resolution,
            "background": "black",
            "radius": 3.0,
            "fov": 45.0,
            "pitch": 20.0,
            "near": 0.1,
            "far": 10.0,
            "ssaa": 2,
            "antialias": True,
        },
    })
    if args.save_renders_dir is not None:
      summary["save_renders_dir"] = str(args.save_renders_dir)

  if want_embedding:
    for name in embedding_metrics:
      values = [item[name] for item in results if item[name] is not None]
      if not values:
        print(f"WARNING: {name} was requested but no conditioning image was scored.")
      summary.update(summarize_metric(values, name))
      summary[f"num_{name}_evaluated"] = len(values)
    # These similarities are absolute, and their scale depends on the sampling
    # and normalization settings, so record them alongside the numbers.
    summary["embedding"] = {
        "num_points": args.num_points,
        "point_color": args.point_color,
        "dtype": args.encoder_dtype,
        "cond_image_dir_template": args.cond_image_dir_template,
        "cond_view": args.cond_view,
        "seed": args.seed,
        **{name: scorer.describe() for name, scorer in scorers.items()},
    }

  summary["skipped_counts"] = {key: len(value) for key, value in skipped.items()}

  payload = {
      "summary": summary,
      "skipped": skipped,
      "results": results,
  }
  print(json.dumps(summary, indent=2))
  if args.output_json is not None:
    write_json(args.output_json, payload)


if __name__ == "__main__":
  main()
