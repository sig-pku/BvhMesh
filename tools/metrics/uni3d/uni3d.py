"""Uni3D model assembly and checkpoint resolution.

Adapted from BAAI's Uni3D implementation (``models/uni3d.py``), trimmed to the
inference path used for the Uni3D-Sim evaluation metric. See ``NOTICE.md`` for
attribution.
"""

from dataclasses import dataclass
from pathlib import Path

import timm
import torch
import torch.nn as nn

from .point_encoder import PointcloudEncoder
from ..state_dict import extract_state_dict

UNI3D_REPO_ID = "BAAI/Uni3D"
UNI3D_LOCAL_DIR = Path("pretrained_models/Uni3D")
CLIP_REPO_ID = "timm/eva02_enormous_patch14_plus_clip_224.laion2b_s9b_b144k"
CLIP_LOCAL_DIR = Path("pretrained_models/open_clip/EVA02-E-14-plus__laion2b_s9b_b144k")
CLIP_FILENAMES = ("open_clip_pytorch_model.bin", "open_clip_model.safetensors")


@dataclass(frozen=True)
class Uni3DConfig:
  """Architecture hyperparameters for one Uni3D model size."""

  name: str
  checkpoint_filename: str
  pc_model: str
  pc_feat_dim: int
  embed_dim: int
  group_size: int
  num_group: int
  pc_encoder_dim: int


UNI3D_CONFIGS = {
    "uni3d-g": Uni3DConfig(
        name="uni3d-g",
        checkpoint_filename="modelzoo/uni3d-g/model.pt",
        pc_model="eva_giant_patch14_560",
        pc_feat_dim=1408,
        embed_dim=1024,
        group_size=32,
        num_group=512,
        pc_encoder_dim=512,
    ),
}


class Uni3D(nn.Module):
  """Wraps the point encoder so official ``point_encoder.*`` weights load as-is."""

  def __init__(self, point_encoder: nn.Module):
    super().__init__()
    self.point_encoder = point_encoder

  def encode_pc(self, pc: torch.Tensor) -> torch.Tensor:
    """Encode a colored point cloud (B, N, 6) into an embedding (B, embed_dim)."""
    xyz = pc[:, :, :3].contiguous()
    color = pc[:, :, 3:].contiguous()
    return self.point_encoder(xyz, color)


def resolve_uni3d_ckpt(config: Uni3DConfig, ckpt: str | Path | None) -> Path:
  """Return a local Uni3D checkpoint path, downloading from the Hub if needed."""
  if ckpt is not None:
    path = Path(ckpt)
    if not path.is_file():
      raise FileNotFoundError(f"Uni3D checkpoint not found: {path}")
    return path

  local = UNI3D_LOCAL_DIR / config.checkpoint_filename
  if local.is_file():
    return local

  from huggingface_hub import hf_hub_download
  return Path(hf_hub_download(
      repo_id=UNI3D_REPO_ID,
      filename=config.checkpoint_filename,
      local_dir=str(UNI3D_LOCAL_DIR)))


def resolve_clip_ckpt(ckpt: str | Path | None) -> Path:
  """Return a local open_clip EVA tower checkpoint, downloading if needed."""
  if ckpt is not None:
    path = Path(ckpt)
    if not path.is_file():
      raise FileNotFoundError(f"CLIP checkpoint not found: {path}")
    return path

  for filename in CLIP_FILENAMES:
    local = CLIP_LOCAL_DIR / filename
    if local.is_file():
      return local

  from huggingface_hub import hf_hub_download
  from huggingface_hub.errors import EntryNotFoundError
  for filename in CLIP_FILENAMES:
    try:
      return Path(hf_hub_download(
          repo_id=CLIP_REPO_ID,
          filename=filename,
          local_dir=str(CLIP_LOCAL_DIR)))
    except EntryNotFoundError:
      continue
  raise RuntimeError(
      f"None of {CLIP_FILENAMES} were found in {CLIP_REPO_ID}.")


def build_uni3d(
    config: Uni3DConfig,
    ckpt_path: Path,
    device: torch.device,
    dtype: torch.dtype) -> tuple[Uni3D, dict[str, list[str]]]:
  """Build Uni3D and load ``ckpt_path`` into it.

  Returns the eval-mode model and a report of missing/unexpected keys.
  """
  try:
    point_transformer = timm.create_model(config.pc_model, pretrained=False)
  except Exception as exc:
    raise RuntimeError(
        f"timm failed to create '{config.pc_model}' (timm {timm.__version__}). "
        "Uni3D requires this trunk to expose .pos_drop/.blocks/.norm/.fc_norm.") from exc

  point_encoder = PointcloudEncoder(
      point_transformer,
      trans_dim=config.pc_feat_dim,
      embed_dim=config.embed_dim,
      group_size=config.group_size,
      num_group=config.num_group,
      encoder_dim=config.pc_encoder_dim)
  model = Uni3D(point_encoder=point_encoder)

  # weights_only=True is not usable: the official checkpoint bundles training
  # metadata (argparse namespace, optimizer state) alongside the weights.
  checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
  state = extract_state_dict(checkpoint, set(model.state_dict()))
  missing, unexpected = model.load_state_dict(state, strict=False)

  encoder_missing = [key for key in missing if key.startswith("point_encoder.")]
  if encoder_missing:
    raise ValueError(
        f"Uni3D checkpoint is missing {len(encoder_missing)} point_encoder weights, "
        f"e.g. {encoder_missing[:5]}")

  model.to(device=device, dtype=dtype)
  model.eval()
  return model, {"missing": list(missing), "unexpected": list(unexpected)}
