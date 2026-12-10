"""Reusable PyTorch Dataset and deterministic normal-only split utilities for MVTec AD."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Literal, Sequence

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import InterpolationMode

from src.data.constants import (
    DEFAULT_IMAGE_SIZE,
    DEFAULT_SEED,
    DEFAULT_VAL_RATIO,
    MVTEC_CATEGORIES,
    SUPPORTED_IMAGE_EXTENSIONS,
    resolve_dataset_root,
)
from src.data.transforms import (
    GeometricConfig,
    NormalizationPreset,
    binarize_original_mask,
    build_image_transform,
    build_mask_transform,
)

SplitName = Literal["train", "val", "test"]


@dataclass(frozen=True)
class MVTecSampleRecord:
    """Metadata record for a single MVTec AD image sample."""

    image_path: Path
    mask_path: Path | None
    label: int  # 0 = Normal (good), 1 = Anomalous
    category: str
    defect_type: str


def resolve_categories(category: str | Sequence[str]) -> tuple[str, ...]:
    """Validate and resolve a single category, a list of categories, or `'all'`.

    Note:
        Single-category loading (e.g. `category="bottle"`) is the primary benchmark
        path for independent per-category model training and evaluation. Passing
        `category="all"` or a list of categories is provided as an opt-in utility
        for multi-category inspection and pipeline testing.
    """
    if isinstance(category, str):
        if category == "all":
            return MVTEC_CATEGORIES
        categories = (category,)
    elif isinstance(category, Sequence):
        categories = tuple(category)
        if not categories:
            raise ValueError("category sequence must not be empty.")
    else:
        raise TypeError(f"category must be str or sequence of str, got {type(category).__name__}.")

    invalid = [c for c in categories if c not in MVTEC_CATEGORIES]
    if invalid:
        raise ValueError(
            f"Unknown MVTec category name(s): {invalid}. "
            f"Valid categories: {list(MVTEC_CATEGORIES)}"
        )

    # Preserve caller order while removing duplicates
    return tuple(dict.fromkeys(categories))


def _list_supported_images(folder: Path) -> list[Path]:
    """Return sorted image files in `folder` across all supported image extensions."""
    return sorted(
        p
        for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
    )


def _index_folder_by_stem(
    files: Sequence[Path],
    folder_label: str,
    strip_mask_suffix: bool = False,
) -> dict[str, Path]:
    """Map file stem -> Path strictly within one folder, rejecting duplicate stems."""
    mapping: dict[str, Path] = {}
    for path in files:
        stem = path.stem
        if strip_mask_suffix:
            if not stem.endswith("_mask"):
                raise ValueError(
                    f"Ground-truth mask {folder_label}/{path.name} does not end with '_mask'."
                )
            stem = stem[: -len("_mask")]
        if stem in mapping:
            raise ValueError(
                f"Duplicate stem '{stem}' inside {folder_label}: "
                f"{mapping[stem].name} and {path.name}."
            )
        mapping[stem] = path
    return mapping


def discover_train_good_records(
    root: Path,
    categories: tuple[str, ...],
) -> dict[str, list[MVTecSampleRecord]]:
    """Discover sorted normal-only `train/good` sample records grouped by category."""
    records_by_cat: dict[str, list[MVTecSampleRecord]] = {}
    for cat in categories:
        train_good_dir = root / cat / "train" / "good"
        if not train_good_dir.is_dir():
            raise FileNotFoundError(f"Expected train/good directory not found: {train_good_dir}")
        img_files = _list_supported_images(train_good_dir)
        if not img_files:
            raise FileNotFoundError(f"No supported images found in {train_good_dir}")
        _index_folder_by_stem(img_files, f"{cat}/train/good")
        records_by_cat[cat] = [
            MVTecSampleRecord(
                image_path=p,
                mask_path=None,
                label=0,
                category=cat,
                defect_type="good",
            )
            for p in img_files
        ]
    return records_by_cat


def split_train_val_records(
    root: str | Path | None,
    category: str | Sequence[str],
    val_ratio: float = DEFAULT_VAL_RATIO,
    seed: int = DEFAULT_SEED,
) -> tuple[list[MVTecSampleRecord], list[MVTecSampleRecord]]:
    """Perform a single-pass deterministic normal-only train/val split from `train/good`.

    Discovers `train/good` files ONCE, computes shuffled split indices ONCE per
    category using `seed`, and returns strictly disjoint `(train_records, val_records)`
    so `create_dataloaders()` can construct separate `train` and `val` Dataset
    instances with distinct transforms and zero data leakage.
    """
    if not (0.0 <= val_ratio < 1.0):
        raise ValueError(f"val_ratio must satisfy 0.0 <= val_ratio < 1.0, got {val_ratio}.")

    dataset_root = resolve_dataset_root(root)
    categories = resolve_categories(category)
    records_by_cat = discover_train_good_records(dataset_root, categories)

    train_records: list[MVTecSampleRecord] = []
    val_records: list[MVTecSampleRecord] = []

    for cat in categories:
        cat_records = records_by_cat[cat]
        n_total = len(cat_records)
        if val_ratio == 0.0:
            train_records.extend(cat_records)
            continue

        if n_total < 2:
            raise ValueError(
                f"Category '{cat}' has only {n_total} train/good image(s); cannot create "
                f"a non-empty validation split with val_ratio={val_ratio}."
            )

        indices = list(range(n_total))
        # Seed independently per category using a deterministic derivation so single-category
        # splits and multi-category splits produce identical indices for the same category.
        rng = random.Random(f"{seed}:{cat}")
        rng.shuffle(indices)

        n_val = max(1, int(round(n_total * val_ratio)))
        n_val = min(n_val, n_total - 1)  # Always keep at least 1 training sample

        val_indices = set(indices[:n_val])
        # Keep deterministic sorted order inside each split for reproducibility
        for idx, rec in enumerate(cat_records):
            if idx in val_indices:
                val_records.append(rec)
            else:
                train_records.append(rec)

    return train_records, val_records


def discover_test_records(
    root: str | Path | None,
    category: str | Sequence[str],
) -> list[MVTecSampleRecord]:
    """Discover official test set records (`test/good` and all `test/<defect_type>`)."""
    dataset_root = resolve_dataset_root(root)
    categories = resolve_categories(category)
    test_records: list[MVTecSampleRecord] = []

    for cat in categories:
        test_dir = dataset_root / cat / "test"
        gt_dir = dataset_root / cat / "ground_truth"
        if not test_dir.is_dir():
            raise FileNotFoundError(f"Expected test directory not found: {test_dir}")
        if not gt_dir.is_dir():
            raise FileNotFoundError(f"Expected ground_truth directory not found: {gt_dir}")

        # 1. Normal test images (`test/good`)
        test_good_dir = test_dir / "good"
        if not test_good_dir.is_dir():
            raise FileNotFoundError(f"Expected test/good directory not found: {test_good_dir}")
        good_files = _list_supported_images(test_good_dir)
        _index_folder_by_stem(good_files, f"{cat}/test/good")
        for img_path in good_files:
            test_records.append(
                MVTecSampleRecord(
                    image_path=img_path,
                    mask_path=None,
                    label=0,
                    category=cat,
                    defect_type="good",
                )
            )

        # 2. Anomalous test images (`test/<defect_type>` <-> `ground_truth/<defect_type>`)
        defect_dirs = sorted(
            d for d in test_dir.iterdir() if d.is_dir() and d.name != "good"
        )
        for defect_dir in defect_dirs:
            defect_type = defect_dir.name
            defect_gt_dir = gt_dir / defect_type
            if not defect_gt_dir.is_dir():
                raise FileNotFoundError(
                    f"Missing ground_truth folder for defect '{defect_type}': {defect_gt_dir}"
                )

            img_files = _list_supported_images(defect_dir)
            mask_files = _list_supported_images(defect_gt_dir)
            img_stem_map = _index_folder_by_stem(img_files, f"{cat}/test/{defect_type}")
            mask_stem_map = _index_folder_by_stem(
                mask_files,
                f"{cat}/ground_truth/{defect_type}",
                strip_mask_suffix=True,
            )

            for stem, img_path in sorted(img_stem_map.items()):
                mask_path = mask_stem_map.get(stem)
                if mask_path is None:
                    raise FileNotFoundError(
                        f"Missing ground-truth mask for {img_path} in {defect_gt_dir} "
                        f"(expected '{stem}_mask.<ext>')."
                    )
                test_records.append(
                    MVTecSampleRecord(
                        image_path=img_path,
                        mask_path=mask_path,
                        label=1,
                        category=cat,
                        defect_type=defect_type,
                    )
                )

    return test_records


class MVTecDataset(Dataset):
    """PyTorch Dataset for the MVTec AD benchmark.

    Key guarantees:
    - Preserves original folder structure untouched.
    - Converts all loaded images (including grayscale `grid`, `screw`, `zipper`)
      to 3-channel RGB `(3, H, W)`.
    - Preserves `original_size` (`[orig_H, orig_W]`) captured before resizing.
    - Converts ground-truth masks explicitly to grayscale (`"L"`) BEFORE binarization.
    - Returns both `mask` (resized via `NEAREST`, shape `(1, H, W)`) and, when
      `include_original_mask=True`, `original_mask` (native resolution `(1, orig_H, orig_W)`).
      When `include_original_mask=False`, the `"original_mask"` key is omitted from
      returned sample dictionaries.
    - Enforces deterministic normal-only splitting from `train/good` for `train` and `val`,
      keeping `test` completely separate.
    """

    def __init__(
        self,
        category: str | Sequence[str],
        split: SplitName = "train",
        root: str | Path | None = None,
        geometric: GeometricConfig | None = None,
        image_size: int | tuple[int, int] = DEFAULT_IMAGE_SIZE,
        center_crop: int | tuple[int, int] | None = None,
        normalization: NormalizationPreset = "imagenet",
        normalization_mean: Sequence[float] | None = None,
        normalization_std: Sequence[float] | None = None,
        interpolation: InterpolationMode = InterpolationMode.BILINEAR,
        photometric_transform: Callable[[Image.Image], Image.Image] | None = None,
        val_ratio: float = DEFAULT_VAL_RATIO,
        seed: int = DEFAULT_SEED,
        include_original_mask: bool = True,
        samples: Sequence[MVTecSampleRecord] | None = None,
    ) -> None:
        if split not in ("train", "val", "test"):
            raise ValueError(f"split must be 'train', 'val', or 'test', got '{split}'.")

        if split in ("val", "test") and photometric_transform is not None:
            raise ValueError(
                f"photometric_transform is only allowed for split='train' (received for split='{split}'). "
                "Validation and test splits must use deterministic base preprocessing only."
            )

        self.root = resolve_dataset_root(root)
        self.categories = resolve_categories(category)
        self.split = split
        self.val_ratio = val_ratio
        self.seed = seed
        self.include_original_mask = include_original_mask
        self.normalization = normalization

        self.geometric = (
            geometric
            if geometric is not None
            else GeometricConfig(image_size=image_size, center_crop=center_crop)
        )
        self.image_transform = build_image_transform(
            geometric=self.geometric,
            normalization=normalization,
            mean=normalization_mean,
            std=normalization_std,
            interpolation=interpolation,
            photometric_transform=photometric_transform,
        )
        self.mask_transform = build_mask_transform(geometric=self.geometric)

        if samples is not None:
            self.samples: list[MVTecSampleRecord] = list(samples)
        elif split == "test":
            self.samples = discover_test_records(self.root, self.categories)
        else:
            train_records, val_records = split_train_val_records(
                root=self.root,
                category=self.categories,
                val_ratio=val_ratio,
                seed=seed,
            )
            if split == "val" and not val_records:
                raise ValueError(
                    "Cannot instantiate split='val' when val_ratio=0.0. "
                    "Use val_ratio > 0.0 (default 0.2) to create a normal-only validation split."
                )
            self.samples = train_records if split == "train" else val_records

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, object]:
        record = self.samples[idx]

        with Image.open(record.image_path) as raw_img:
            orig_w, orig_h = raw_img.size
            rgb_img = raw_img.convert("RGB")

        image_tensor = self.image_transform(rgb_img)
        final_h, final_w = self.geometric.final_size

        if record.mask_path is None:
            mask_tensor = torch.zeros((1, final_h, final_w), dtype=torch.float32)
            original_mask_tensor = (
                torch.zeros((1, orig_h, orig_w), dtype=torch.float32)
                if self.include_original_mask
                else None
            )
            mask_path_str = ""
        else:
            with Image.open(record.mask_path) as raw_mask:
                mw, mh = raw_mask.size
                if (mw, mh) != (orig_w, orig_h):
                    raise ValueError(
                        f"Native mask dimensions {(mh, mw)} do not match image dimensions "
                        f"{(orig_h, orig_w)} for {record.image_path} and {record.mask_path}."
                    )
                mask_gray = raw_mask.convert("L")
            mask_tensor = self.mask_transform(mask_gray)
            original_mask_tensor = (
                binarize_original_mask(mask_gray) if self.include_original_mask else None
            )
            mask_path_str = str(record.mask_path)

        sample: dict[str, object] = {
            "image": image_tensor,
            "label": int(record.label),
            "mask": mask_tensor,
            "original_size": torch.tensor([orig_h, orig_w], dtype=torch.long),
            "category": record.category,
            "defect_type": record.defect_type,
            "image_path": str(record.image_path),
            "mask_path": mask_path_str,
        }
        if original_mask_tensor is not None:
            sample["original_mask"] = original_mask_tensor

        return sample
