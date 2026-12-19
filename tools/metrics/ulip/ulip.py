"""ULIP-2 model assembly and checkpoint resolution.

Adapted from Salesforce's ULIP implementation (``models/ULIP_models.py``,
``ULIP2_WITH_OPENCLIP`` / ``ULIP2_PointBERT_Colored``), trimmed to the inference
path used for the ULIP-Sim evaluation metric. See ``NOTICE.md`` for attribution.
"""

from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn

from ..state_dict import extract_state_dict
from .point_encoder import PointTransformerColored

ULIP_REPO_ID = "SFXX/ulip"
ULIP_REPO_TYPE = "dataset"
ULIP_LOCAL_DIR = Path("pretrained_models/ULIP")
CLIP_REPO_ID = "laion/CLIP-ViT-bigG-14-laion2B-39B-b160k"
CLIP_LOCAL_DIR = Path("pretrained_models/open_clip/ViT-bigG-14__laion2b_s39b_b160k")
CLIP_FILENAMES = ("open_clip_pytorch_model.bin", "open_clip_model.safetensors")


@dataclass(frozen=True)
class UlipConfig:
  """Architecture hyperparameters for one ULIP model variant.

  Values mirror ``models/pointbert/ULIP_2_PointBERT_10k_colored_pointclouds.yaml``
  and the ``ULIP2_PointBERT_Colored`` builder.
  """

  name: str
  checkpoint_filename: str
  clip_model: str
  trans_dim: int
  depth: int
  num_heads: int
  group_size: int
  num_group: int
  encoder_dims: int
  pc_feat_dims: int
  embed_dim: int
  num_points: int


ULIP_CONFIGS = {
    "ulip2-pointbert-10k-xyzrgb": UlipConfig(
        name="ulip2-pointbert-10k-xyzrgb",
        checkpoint_filename=(
            "ULIP-2/pretrained_models/"
            "ULIP-2-PointBERT-10k-xyzrgb-pc-vit_g-objaverse_shapenet-pretrained.pt"),
        clip_model="ViT-bigG-14",
        trans_dim=384,
        depth=18,
        num_heads=6,
        group_size=32,
        num_group=512,
        encoder_dims=256,
        pc_feat_dims=768,
        embed_dim=1280,
        num_points=10000,
    ),
}


class Ulip(nn.Module):
  """Wraps the point encoder and projection so official weights load as-is."""

  def __init__(self, point_encoder: nn.Module, pc_feat_dims: int, embed_dim: int):
    super().__init__()
    self.point_encoder = point_encoder
    self.pc_projection = nn.Parameter(torch.empty(pc_feat_dims, embed_dim))

  def encode_pc(self, pc: torch.Tensor) -> torch.Tensor:
    """Encode a colored point cloud (B, N, 6) into an embedding (B, embed_dim).

    Unlike Uni3D, the upstream encoder consumes the concatenated xyzrgb tensor
    and splits it internally.
    """
    return self.point_encoder(pc) @ self.pc_projection


def resolve_ulip_ckpt(config: UlipConfig, ckpt: str | Path | None) -> Path:
  """Return a local ULIP checkpoint path, downloading from the Hub if needed.

  The weights live in a Hub *dataset* repo, not a model repo.
  """
  if ckpt is not None:
    path = Path(ckpt)
    if not path.is_file():
      raise FileNotFoundError(f"ULIP checkpoint not found: {path}")
    return path

  local = ULIP_LOCAL_DIR / config.checkpoint_filename
  if local.is_file():
    return local

  from huggingface_hub import hf_hub_download
  return Path(hf_hub_download(
      repo_id=ULIP_REPO_ID,
      repo_type=ULIP_REPO_TYPE,
      filename=config.checkpoint_filename,
      local_dir=str(ULIP_LOCAL_DIR)))


def resolve_clip_ckpt(ckpt: str | Path | None) -> Path:
  """Return a local open_clip ViT-bigG-14 checkpoint, downloading if needed."""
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
  raise RuntimeError(f"None of {CLIP_FILENAMES} were found in {CLIP_REPO_ID}.")


def build_ulip(
    config: UlipConfig,
    ckpt_path: Path,
    device: torch.device,
    dtype: torch.dtype) -> tuple[Ulip, dict[str, list[str]]]:
  """Build ULIP-2 and load ``ckpt_path`` into it.

  Returns the eval-mode model and a report of missing/unexpected keys.
  """
  point_encoder = PointTransformerColored(
      trans_dim=config.trans_dim,
      depth=config.depth,
      num_heads=config.num_heads,
      group_size=config.group_size,
      num_group=config.num_group,
      encoder_dims=config.encoder_dims)
  model = Ulip(
      point_encoder=point_encoder,
      pc_feat_dims=config.pc_feat_dims,
      embed_dim=config.embed_dim)

  # weights_only=True is not usable: the official checkpoint bundles optimizer
  # and grad-scaler state alongside the weights.
  checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
  state = extract_state_dict(checkpoint, set(model.state_dict()))
  missing, unexpected = model.load_state_dict(state, strict=False)

  if missing:
    raise ValueError(
        f"ULIP checkpoint is missing {len(missing)} weights, e.g. {missing[:5]}")

  model.to(device=device, dtype=dtype)
  model.eval()
  return model, {"missing": list(missing), "unexpected": list(unexpected)}
