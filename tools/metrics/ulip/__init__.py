"""ULIP-2 colored PointBERT encoder used by the ULIP-Sim evaluation metric."""

from .ulip import (
    ULIP_CONFIGS,
    Ulip,
    UlipConfig,
    build_ulip,
    resolve_clip_ckpt,
    resolve_ulip_ckpt,
)

__all__ = [
    "ULIP_CONFIGS",
    "Ulip",
    "UlipConfig",
    "build_ulip",
    "resolve_clip_ckpt",
    "resolve_ulip_ckpt",
]
