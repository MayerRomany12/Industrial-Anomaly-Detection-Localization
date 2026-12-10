"""Official EfficientAD-M pretrained teacher weights and Imagenette penalty dataset helpers."""

from __future__ import annotations

import hashlib
import tarfile
import urllib.request
import zipfile
from pathlib import Path

import torch

from src.models.efficientad.architecture import PDNMedium

# Official Anomalib / Open Edge Platform release URLs & verified SHA-256 checksums
EFFICIENTAD_WEIGHTS_URL = (
    "https://github.com/open-edge-platform/anomalib/releases/download/"
    "efficientad_pretrained_weights/efficientad_pretrained_weights.zip"
)
EFFICIENTAD_WEIGHTS_SHA256 = (
    "c09aeaa2b33f244b3261a5efdaeae8f8284a949470a4c5a526c61275fe62684a"
)

IMAGENETTE_URL = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2.tgz"
IMAGENETTE_SHA256 = (
    "6cbfac238434d89fe99e651496f0812ebc7a10fa62bd42d6874042bf01de4efd"
)

DEFAULT_ARTIFACTS_ROOT = Path("artifacts") / "efficientad"
DEFAULT_TEACHER_WEIGHTS_DIR = DEFAULT_ARTIFACTS_ROOT / "pretrained_weights"
DEFAULT_IMAGENETTE_DIR = DEFAULT_ARTIFACTS_ROOT / "pretraining_data"
TEACHER_MEDIUM_RELPATH = Path("efficientad_pretrained_weights") / "pretrained_teacher_medium.pth"


def compute_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a file in streaming chunks."""
    digest = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_sha256(file_path: Path, expected_sha256: str) -> None:
    """Raise ValueError if `file_path`'s SHA-256 does not match `expected_sha256`."""
    actual = compute_sha256(file_path)
    if actual.lower() != expected_sha256.lower():
        raise ValueError(
            f"SHA-256 mismatch for {file_path}:\n"
            f"  expected: {expected_sha256}\n"
            f"  actual  : {actual}"
        )


def ensure_teacher_medium_weights(
    cache_dir: str | Path = DEFAULT_TEACHER_WEIGHTS_DIR,
) -> Path:
    """Ensure official `pretrained_teacher_medium.pth` is downloaded and SHA-256 verified."""
    root = Path(cache_dir)
    root.mkdir(parents=True, exist_ok=True)
    weights_path = root / TEACHER_MEDIUM_RELPATH
    zip_path = root / "efficientad_pretrained_weights.zip"

    if zip_path.is_file():
        verify_sha256(zip_path, EFFICIENTAD_WEIGHTS_SHA256)
    elif not weights_path.is_file():
        urllib.request.urlretrieve(EFFICIENTAD_WEIGHTS_URL, zip_path)
        verify_sha256(zip_path, EFFICIENTAD_WEIGHTS_SHA256)

    if not weights_path.is_file():
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(root)

    if not weights_path.is_file():
        raise FileNotFoundError(
            f"Expected pretrained teacher file not found after extraction: {weights_path}"
        )
    return weights_path


def load_pretrained_teacher_medium(
    teacher: PDNMedium,
    weights_path: str | Path | None = None,
    map_location: str | torch.device = "cpu",
) -> Path:
    """Load official WideResNet-101-distilled weights into `PDNMedium` with `strict=True`.

    Verifies exact parameter shapes and guarantees zero missing or unexpected keys.
    """
    resolved_path = (
        Path(weights_path)
        if weights_path is not None
        else ensure_teacher_medium_weights()
    )
    if not resolved_path.is_file():
        raise FileNotFoundError(f"Teacher weights file not found: {resolved_path}")

    state_dict = torch.load(resolved_path, map_location=map_location, weights_only=True)
    incompatible = teacher.load_state_dict(state_dict, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(
            f"Incompatible teacher state_dict keys: missing={incompatible.missing_keys}, "
            f"unexpected={incompatible.unexpected_keys}"
        )
    for param in teacher.parameters():
        param.requires_grad = False
    teacher.eval()
    return resolved_path


def ensure_imagenette_dataset(
    cache_dir: str | Path = DEFAULT_IMAGENETTE_DIR,
) -> Path:
    """Ensure official `imagenette2.tgz` is downloaded, SHA-256 verified, and extracted.

    Returns:
        Path to `<cache_dir>/imagenette2/train`.
    """
    root = Path(cache_dir)
    root.mkdir(parents=True, exist_ok=True)
    train_dir = root / "imagenette2" / "train"
    tgz_path = root / "imagenette2.tgz"

    if tgz_path.is_file():
        verify_sha256(tgz_path, IMAGENETTE_SHA256)
    elif not train_dir.is_dir():
        urllib.request.urlretrieve(IMAGENETTE_URL, tgz_path)
        verify_sha256(tgz_path, IMAGENETTE_SHA256)

    if not train_dir.is_dir():
        with tarfile.open(tgz_path, "r:gz") as tf:
            tf.extractall(root)

    if not train_dir.is_dir():
        raise FileNotFoundError(
            f"Expected Imagenette train directory not found after extraction: {train_dir}"
        )
    return train_dir
