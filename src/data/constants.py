"""Shared constants and dataset path helpers for MVTec AD."""

from __future__ import annotations

import os
from pathlib import Path

MVTEC_CATEGORIES: tuple[str, ...] = (
    "bottle",
    "cable",
    "capsule",
    "carpet",
    "grid",
    "hazelnut",
    "leather",
    "metal_nut",
    "pill",
    "screw",
    "tile",
    "toothbrush",
    "transistor",
    "wood",
    "zipper",
)

SUPPORTED_IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
)

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)

DEFAULT_IMAGE_SIZE: tuple[int, int] = (256, 256)
DEFAULT_VAL_RATIO: float = 0.2
DEFAULT_SEED: int = 42
DEFAULT_MVTEC_ROOT: Path = Path("mvtec_anomaly_detection")


def resolve_dataset_root(root: str | Path | None = None) -> Path:
    """Resolve the local MVTec AD root directory.

    Priority:
    1. Explicit `root` argument if provided.
    2. `MVTEC_ROOT` environment variable if set.
    3. Default `./mvtec_anomaly_detection`.
    """
    if root is not None:
        return Path(root)
    env_root = os.environ.get("MVTEC_ROOT")
    if env_root:
        return Path(env_root)
    return DEFAULT_MVTEC_ROOT
