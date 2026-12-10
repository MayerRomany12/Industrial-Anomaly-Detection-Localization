"""DataLoader factory and resolution-safe collation for the shared MVTec AD pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Sequence

import torch
from PIL import Image
from torch.utils.data import DataLoader
from torch.utils.data._utils.collate import default_collate
from torchvision.transforms import InterpolationMode

from src.data.constants import DEFAULT_IMAGE_SIZE, DEFAULT_SEED, DEFAULT_VAL_RATIO
from src.data.mvtec import (
    MVTecDataset,
    discover_test_records,
    split_train_val_records,
)
from src.data.transforms import GeometricConfig, NormalizationPreset


def mvtec_collate_fn(batch: list[dict[str, object]]) -> dict[str, object]:
    """Collate a list of MVTecDataset sample dictionaries safely across native resolutions.

    - Uniform fields (`image`, `label`, `mask`, `original_size`, `category`,
      `defect_type`, `image_path`, `mask_path`) are collated with PyTorch's
      standard `default_collate`.
    - When `original_mask` is present (`include_original_mask=True`):
      * If every sample in the batch shares the same native `(1, orig_H, orig_W)`
        shape (always true for single-category MVTec batches), `original_mask`
        is stacked into a `FloatTensor` of shape `(B, 1, orig_H, orig_W)`.
      * If samples have heterogeneous native resolutions (e.g. a multi-category
        batch with `category="all"`), `original_mask` is returned as a
        `list[torch.Tensor]` of length `B` to prevent stack-shape errors.
    """
    if not batch:
        raise ValueError("Cannot collate an empty batch.")

    has_original_mask = "original_mask" in batch[0]
    original_masks: list[torch.Tensor] | None = None

    if has_original_mask:
        original_masks = [item["original_mask"] for item in batch]  # type: ignore[misc]
        stripped_batch = [
            {k: v for k, v in item.items() if k != "original_mask"} for item in batch
        ]
    else:
        stripped_batch = batch

    collated: dict[str, object] = default_collate(stripped_batch)

    if original_masks is not None:
        shapes = {tuple(m.shape) for m in original_masks}
        if len(shapes) == 1:
            collated["original_mask"] = torch.stack(original_masks, dim=0)
        else:
            collated["original_mask"] = original_masks

    return collated


def create_dataloaders(
    category: str | Sequence[str],
    root: str | Path | None = None,
    batch_size: int = 32,
    eval_batch_size: int | None = None,
    val_ratio: float = DEFAULT_VAL_RATIO,
    seed: int = DEFAULT_SEED,
    geometric: GeometricConfig | None = None,
    image_size: int | tuple[int, int] = DEFAULT_IMAGE_SIZE,
    center_crop: int | tuple[int, int] | None = None,
    normalization: NormalizationPreset = "imagenet",
    normalization_mean: Sequence[float] | None = None,
    normalization_std: Sequence[float] | None = None,
    interpolation: InterpolationMode = InterpolationMode.BILINEAR,
    train_photometric_transform: Callable[[Image.Image], Image.Image] | None = None,
    include_original_mask: bool = True,
    num_workers: int = 0,
    pin_memory: bool | None = None,
    drop_last: bool = False,
    persistent_workers: bool = False,
    shuffle_train: bool = True,
) -> dict[str, DataLoader | None]:
    """Create `train`, `val`, and `test` DataLoaders using a single-pass normal-only split.

    Guarantees:
    1. Discovers `train/good` files ONCE and computes deterministic split indices ONCE
       using `seed`.
    2. Instantiates strictly separate `train_dataset` and `val_dataset` objects from
       those disjoint sample slices so `train_photometric_transform` is NEVER applied
       to validation or test images.
    3. Keeps the official `test` set completely isolated for final evaluation.
    4. When `val_ratio == 0.0`, `"val"` is `None` (and validation-based threshold
       calibration must not be used; never substitute `test` for missing validation).

    Args:
        category: Target MVTec AD category (e.g., `"bottle"`). Single-category loading
            is the primary benchmark path for per-category model training. Passing a
            list of categories or `"all"` is supported as an opt-in utility.
        root: Local MVTec AD root directory (defaults to `$MVTEC_ROOT` or
            `./mvtec_anomaly_detection`).
        batch_size: Batch size for the training DataLoader.
        eval_batch_size: Batch size for validation/test DataLoaders (defaults to `batch_size`).
        val_ratio: Fraction of `train/good` reserved for normal-only validation (default `0.2`).
        seed: Random seed controlling both train/val splitting and training shuffle order.
        geometric: Optional shared `GeometricConfig` (overrides `image_size`/`center_crop`).
        image_size: Resize `(H, W)` applied before optional `center_crop`.
        center_crop: Optional `(crop_H, crop_W)` applied after resize.
        normalization: `"imagenet"`, `"zero_one"`, `"minus_one_one"`, or `"custom"`.
        normalization_mean: 3-channel mean when `normalization="custom"`.
        normalization_std: 3-channel std when `normalization="custom"`.
        interpolation: Image resize interpolation (masks always use `NEAREST`).
        train_photometric_transform: Optional NON-GEOMETRIC transform applied ONLY to `train`.
        include_original_mask: If `True` (default), includes native-resolution `original_mask`.
            If `False`, omits the `"original_mask"` key from batches.
        num_workers: DataLoader worker count (default `0` for Windows portability; set `> 0`
            on Linux/multi-core machines inside `if __name__ == "__main__":`).
        pin_memory: Pin host memory for faster GPU transfer (defaults to `torch.cuda.is_available()`).
        drop_last: Drop incomplete final batch for the training loader only.
        persistent_workers: Keep workers alive across epochs (automatically disabled when
            `num_workers == 0`).
        shuffle_train: Shuffle training batches deterministically using `seed`.

    Returns:
        Dictionary `{"train": DataLoader, "val": DataLoader | None, "test": DataLoader}`.
    """
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}.")
    eval_bs = batch_size if eval_batch_size is None else eval_batch_size
    if eval_bs <= 0:
        raise ValueError(f"eval_batch_size must be positive, got {eval_bs}.")
    if num_workers < 0:
        raise ValueError(f"num_workers must be >= 0, got {num_workers}.")

    resolved_pin_memory = torch.cuda.is_available() if pin_memory is None else pin_memory
    use_persistent = bool(persistent_workers and num_workers > 0)

    geom = (
        geometric
        if geometric is not None
        else GeometricConfig(image_size=image_size, center_crop=center_crop)
    )

    # Single-pass discovery and split (never re-split independently inside each Dataset)
    train_records, val_records = split_train_val_records(
        root=root,
        category=category,
        val_ratio=val_ratio,
        seed=seed,
    )
    test_records = discover_test_records(root=root, category=category)

    common_kwargs = dict(
        category=category,
        root=root,
        geometric=geom,
        normalization=normalization,
        normalization_mean=normalization_mean,
        normalization_std=normalization_std,
        interpolation=interpolation,
        val_ratio=val_ratio,
        seed=seed,
        include_original_mask=include_original_mask,
    )

    train_dataset = MVTecDataset(
        split="train",
        photometric_transform=train_photometric_transform,
        samples=train_records,
        **common_kwargs,
    )
    val_dataset = (
        MVTecDataset(
            split="val",
            photometric_transform=None,
            samples=val_records,
            **common_kwargs,
        )
        if val_records
        else None
    )
    test_dataset = MVTecDataset(
        split="test",
        photometric_transform=None,
        samples=test_records,
        **common_kwargs,
    )

    train_generator = torch.Generator()
    train_generator.manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=shuffle_train,
        generator=train_generator if shuffle_train else None,
        num_workers=num_workers,
        pin_memory=resolved_pin_memory,
        drop_last=drop_last,
        persistent_workers=use_persistent,
        collate_fn=mvtec_collate_fn,
    )
    val_loader = (
        DataLoader(
            val_dataset,
            batch_size=eval_bs,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=resolved_pin_memory,
            drop_last=False,
            persistent_workers=use_persistent,
            collate_fn=mvtec_collate_fn,
        )
        if val_dataset is not None
        else None
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=eval_bs,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=resolved_pin_memory,
        drop_last=False,
        persistent_workers=use_persistent,
        collate_fn=mvtec_collate_fn,
    )

    return {
        "train": train_loader,
        "val": val_loader,
        "test": test_loader,
    }
