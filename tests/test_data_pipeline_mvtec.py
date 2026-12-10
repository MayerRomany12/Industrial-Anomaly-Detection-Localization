"""Integration tests against the real local MVTec AD dataset.

Because `mvtec_anomaly_detection/` is excluded from GitHub, these tests look for
the local dataset at `$MVTEC_ROOT` or `./mvtec_anomaly_detection`. If the dataset
is not present locally, this module skips cleanly with a helpful message while
CI-safe unit tests in `tests/test_data_pipeline_unit.py` continue to run.
"""

from __future__ import annotations

import pytest
import torch

from src.data import (
    MVTEC_CATEGORIES,
    MVTecDataset,
    align_anomaly_map,
    create_dataloaders,
    resolve_dataset_root,
)

DATASET_ROOT = resolve_dataset_root()

pytestmark = pytest.mark.skipif(
    not DATASET_ROOT.is_dir(),
    reason=(
        f"Local MVTec AD dataset not found at '{DATASET_ROOT.resolve()}'. "
        "Place MVTec AD in './mvtec_anomaly_detection' or set the MVTEC_ROOT "
        "environment variable to run real-dataset integration tests."
    ),
)


def test_all_15_categories_load_cleanly() -> None:
    for category in MVTEC_CATEGORIES:
        loaders = create_dataloaders(
            category=category,
            root=DATASET_ROOT,
            batch_size=8,
            val_ratio=0.2,
            seed=42,
            image_size=(256, 256),
            include_original_mask=False,
        )
        assert len(loaders["train"].dataset) > 0
        assert loaders["val"] is not None and len(loaders["val"].dataset) > 0
        assert len(loaders["test"].dataset) > 0

        # Ensure train and val are strictly normal-only and disjoint
        train_paths = {r.image_path for r in loaders["train"].dataset.samples}
        val_paths = {r.image_path for r in loaders["val"].dataset.samples}
        test_paths = {r.image_path for r in loaders["test"].dataset.samples}
        assert train_paths.isdisjoint(val_paths)
        assert train_paths.isdisjoint(test_paths)
        assert val_paths.isdisjoint(test_paths)
        assert all(r.label == 0 for r in loaders["train"].dataset.samples)
        assert all(r.label == 0 for r in loaders["val"].dataset.samples)


@pytest.mark.parametrize(
    "category,expected_native_hw",
    [
        ("bottle", [900, 900]),       # RGB
        ("cable", [1024, 1024]),      # RGB
        ("metal_nut", [700, 700]),    # RGB
        ("grid", [1024, 1024]),       # Grayscale -> RGB
        ("screw", [1024, 1024]),      # Grayscale -> RGB
        ("zipper", [1024, 1024]),     # Grayscale -> RGB
    ],
)
def test_single_category_batches_rgb_and_grayscale(
    category: str,
    expected_native_hw: list[int],
) -> None:
    loaders = create_dataloaders(
        category=category,
        root=DATASET_ROOT,
        batch_size=4,
        image_size=(256, 256),
        center_crop=(224, 224),
        normalization="imagenet",
        include_original_mask=True,
    )

    train_batch = next(iter(loaders["train"]))
    assert train_batch["image"].shape == (4, 3, 224, 224)
    assert train_batch["mask"].shape == (4, 1, 224, 224)
    assert isinstance(train_batch["original_mask"], torch.Tensor)
    assert list(train_batch["original_mask"].shape) == [4, 1, *expected_native_hw]
    assert train_batch["label"].tolist() == [0, 0, 0, 0]
    assert train_batch["category"] == [category] * 4
    assert train_batch["mask"].sum().item() == 0.0
    assert train_batch["original_mask"].sum().item() == 0.0

    # Verify both a normal test sample (index 0) and an anomalous test sample (index -1)
    test_ds: MVTecDataset = loaders["test"].dataset  # type: ignore[assignment]
    normal_item = test_ds[0]
    anom_item = test_ds[-1]

    assert normal_item["label"] == 0
    assert normal_item["mask"].sum().item() == 0.0
    assert normal_item["original_mask"].sum().item() == 0.0
    assert normal_item["original_size"].tolist() == expected_native_hw

    assert anom_item["label"] == 1
    assert anom_item["defect_type"] != "good"
    assert anom_item["mask"].shape == (1, 224, 224)
    assert anom_item["original_mask"].shape == (1, *expected_native_hw)
    assert set(torch.unique(anom_item["mask"]).tolist()).issubset({0.0, 1.0})
    assert set(torch.unique(anom_item["original_mask"]).tolist()).issubset({0.0, 1.0})
    assert anom_item["original_mask"].sum().item() > 0.0


def test_multi_category_mixed_resolution_batch_and_anomaly_map_alignment() -> None:
    ds = MVTecDataset(
        category=["bottle", "metal_nut", "grid"],
        split="test",
        root=DATASET_ROOT,
        image_size=(256, 256),
        include_original_mask=True,
    )
    # Grab 1 sample from each category (900x900, 700x700, 1024x1024)
    cat_samples = {}
    for idx, rec in enumerate(ds.samples):
        if rec.label == 1 and rec.category not in cat_samples:
            cat_samples[rec.category] = ds[idx]
        if len(cat_samples) == 3:
            break

    from src.data import mvtec_collate_fn

    batch = mvtec_collate_fn(list(cat_samples.values()))
    assert batch["image"].shape == (3, 3, 256, 256)
    assert isinstance(batch["original_mask"], list)
    assert len(batch["original_mask"]) == 3

    fake_maps = torch.rand(3, 64, 64, dtype=torch.float32)
    aligned = align_anomaly_map(fake_maps, target_size=batch["original_size"])
    assert isinstance(aligned, list)
    for aligned_map, orig_mask in zip(aligned, batch["original_mask"]):
        assert aligned_map.shape == tuple(orig_mask.shape[1:])
