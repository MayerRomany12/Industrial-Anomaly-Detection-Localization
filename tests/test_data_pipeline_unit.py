"""CI-safe unit tests for the MVTec AD data pipeline and shared model interface.

These tests construct lightweight synthetic MVTec-formatted directories inside `tmp_path`
so they can run anywhere (local machines or CI) without downloading the full MVTec AD
dataset. For tests against the real local dataset, see `tests/test_data_pipeline_mvtec.py`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image, ImageEnhance

from scripts.verify_dataset import main as verify_main
from src.data import (
    GeometricConfig,
    MVTecDataset,
    align_anomaly_map,
    binarize_original_mask,
    build_image_transform,
    build_mask_transform,
    create_dataloaders,
)
from src.models import (
    ModelConfig,
    PredictionResult,
    PreprocessingConfig,
    ThresholdConfig,
    TransformSpec,
    calibrate_quantile_threshold,
    calibrate_threshold_config,
)


def _save_image(path: Path, array: np.ndarray, mode: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array, mode=mode).save(path)


def _create_synthetic_mvtec(root: Path) -> Path:
    """Create a miniature 2-category synthetic MVTec AD tree with mixed modes & extensions.

    - `bottle`: RGB (120 x 100), `.png` images, `.png` masks, two defect folders sharing stem `000`
    - `grid`: Grayscale `L` (160 x 140), `.png` images, `.bmp` masks (tests independent extension matching)
    """
    # --- Category 1: bottle (RGB, H=120, W=100) ---
    for i in range(10):
        arr = np.full((120, 100, 3), fill_value=20 + i * 10, dtype=np.uint8)
        _save_image(root / "bottle" / "train" / "good" / f"{i:03d}.png", arr, "RGB")

    for i in range(2):
        arr = np.full((120, 100, 3), fill_value=50 + i * 10, dtype=np.uint8)
        _save_image(root / "bottle" / "test" / "good" / f"{i:03d}.png", arr, "RGB")

    for defect, rect in (("broken_large", (20, 60, 15, 55)), ("broken_small", (70, 100, 50, 80))):
        r0, r1, c0, c1 = rect
        for i in range(2):
            img = np.full((120, 100, 3), fill_value=30, dtype=np.uint8)
            img[r0:r1, c0:c1, :] = 220
            mask = np.zeros((120, 100), dtype=np.uint8)
            mask[r0:r1, c0:c1] = 255
            _save_image(root / "bottle" / "test" / defect / f"{i:03d}.png", img, "RGB")
            _save_image(
                root / "bottle" / "ground_truth" / defect / f"{i:03d}_mask.png", mask, "L"
            )

    # --- Category 2: grid (Grayscale L, H=160, W=140, mixed mask extension .bmp) ---
    for i in range(8):
        arr = np.full((160, 140), fill_value=40 + i * 10, dtype=np.uint8)
        _save_image(root / "grid" / "train" / "good" / f"{i:03d}.png", arr, "L")

    for i in range(2):
        arr = np.full((160, 140), fill_value=80, dtype=np.uint8)
        _save_image(root / "grid" / "test" / "good" / f"{i:03d}.png", arr, "L")

    for i in range(2):
        img = np.full((160, 140), fill_value=40, dtype=np.uint8)
        img[30:90, 40:100] = 240
        # Save mask as RGB .bmp to verify grayscale conversion BEFORE binarization + independent ext
        mask_rgb = np.zeros((160, 140, 3), dtype=np.uint8)
        mask_rgb[30:90, 40:100, :] = 255
        _save_image(root / "grid" / "test" / "bent" / f"{i:03d}.png", img, "L")
        _save_image(root / "grid" / "ground_truth" / "bent" / f"{i:03d}_mask.bmp", mask_rgb, "RGB")

    return root


@pytest.fixture()
def synthetic_mvtec(tmp_path: Path) -> Path:
    return _create_synthetic_mvtec(tmp_path / "mvtec_mock")


def test_geometric_config_resize_center_crop_and_spatial_alignment() -> None:
    """Explicit test: center_crop produces exact final_size and keeps image & mask aligned."""
    geom = GeometricConfig(image_size=(256, 256), center_crop=(128, 128))
    assert geom.image_size == (256, 256)
    assert geom.center_crop == (128, 128)
    assert geom.final_size == (128, 128)

    with pytest.raises(ValueError, match="center_crop"):
        GeometricConfig(image_size=(128, 128), center_crop=(256, 128))

    # Draw an asymmetric off-center bright block inside the central crop region of a 256x256 canvas
    canvas = np.zeros((256, 256), dtype=np.uint8)
    # In 256x256, center crop (128, 128) spans rows [64:192], cols [64:192].
    # Place an asymmetric rectangle at rows [80:120], cols [130:180] (top-right inside crop).
    canvas[80:120, 130:180] = 255

    img_pil = Image.fromarray(np.stack([canvas, canvas, canvas], axis=-1), mode="RGB")
    mask_pil = Image.fromarray(canvas, mode="L")

    img_tf = build_image_transform(geom, normalization="zero_one")
    mask_tf = build_mask_transform(geom)

    img_tensor = img_tf(img_pil)
    mask_tensor = mask_tf(mask_pil)

    assert img_tensor.shape == (3, 128, 128)
    assert mask_tensor.shape == (1, 128, 128)
    assert set(torch.unique(mask_tensor).tolist()) == {0.0, 1.0}

    # Exact pixel-level spatial alignment check between image channel 0 and binary mask
    img_binary = (img_tensor[0] > 0.5).to(torch.float32)
    assert torch.equal(img_binary, mask_tensor[0])
    # Verify asymmetry stayed in top-right quadrant of the 128x128 crop: rows [16:56], cols [66:116]
    assert mask_tensor[0, 16:56, 66:116].mean().item() == 1.0
    assert mask_tensor[0, 64:, :64].sum().item() == 0.0


def test_normalization_presets_do_not_affect_binary_masks(synthetic_mvtec: Path) -> None:
    for norm, kwargs in (
        ("imagenet", {}),
        ("zero_one", {}),
        ("minus_one_one", {}),
        ("custom", {"normalization_mean": (0.2, 0.3, 0.4), "normalization_std": (0.5, 0.5, 0.5)}),
    ):
        ds = MVTecDataset(
            category="bottle",
            split="test",
            root=synthetic_mvtec,
            image_size=(64, 64),
            normalization=norm,  # type: ignore[arg-type]
            **kwargs,
        )
        sample = ds[-1]  # anomalous sample
        assert sample["image"].shape == (3, 64, 64)
        assert sample["mask"].shape == (1, 64, 64)
        assert set(torch.unique(sample["mask"]).tolist()).issubset({0.0, 1.0})
        if norm == "zero_one":
            assert 0.0 <= sample["image"].min().item() <= sample["image"].max().item() <= 1.0
        elif norm == "minus_one_one":
            assert -1.0 <= sample["image"].min().item() <= sample["image"].max().item() <= 1.0


def test_grayscale_to_rgb_and_extension_independent_mask_loading(synthetic_mvtec: Path) -> None:
    ds = MVTecDataset(
        category="grid",
        split="test",
        root=synthetic_mvtec,
        image_size=(64, 64),
        include_original_mask=True,
    )
    normal_sample = ds[0]
    anom_sample = ds[-1]

    # Grayscale input converted to 3-channel RGB
    assert normal_sample["image"].shape == (3, 64, 64)
    assert normal_sample["label"] == 0
    assert normal_sample["mask"].shape == (1, 64, 64)
    assert normal_sample["mask"].sum().item() == 0.0
    assert normal_sample["original_mask"].shape == (1, 160, 140)
    assert normal_sample["original_mask"].sum().item() == 0.0
    assert normal_sample["original_size"].tolist() == [160, 140]
    assert normal_sample["mask_path"] == ""

    # Anomalous `.png` image paired with RGB `.bmp` mask converted to grayscale before binarization
    assert anom_sample["image"].shape == (3, 64, 64)
    assert anom_sample["label"] == 1
    assert anom_sample["mask_path"].endswith("001_mask.bmp")
    assert anom_sample["original_mask"].shape == (1, 160, 140)
    assert set(torch.unique(anom_sample["original_mask"]).tolist()) == {0.0, 1.0}
    assert anom_sample["original_mask"].sum().item() == 60 * 60

    # Verify include_original_mask=False omits key completely
    ds_no_orig = MVTecDataset(
        category="grid",
        split="test",
        root=synthetic_mvtec,
        image_size=(64, 64),
        include_original_mask=False,
    )
    assert "original_mask" not in ds_no_orig[0]


def test_single_pass_split_zero_leakage_and_separate_train_eval_transforms(
    synthetic_mvtec: Path,
) -> None:
    call_counter = {"train_aug_calls": 0}

    def bright_aug(img: Image.Image) -> Image.Image:
        call_counter["train_aug_calls"] += 1
        return ImageEnhance.Brightness(img).enhance(1.1)

    loaders_a = create_dataloaders(
        category="bottle",
        root=synthetic_mvtec,
        batch_size=4,
        val_ratio=0.2,
        seed=42,
        image_size=(64, 64),
        train_photometric_transform=bright_aug,
    )
    loaders_b = create_dataloaders(
        category="bottle",
        root=synthetic_mvtec,
        batch_size=4,
        val_ratio=0.2,
        seed=42,
        image_size=(64, 64),
    )

    train_ds = loaders_a["train"].dataset
    val_ds = loaders_a["val"].dataset
    test_ds = loaders_a["test"].dataset

    # Separate Dataset instances with deterministic identical splits across runs
    assert train_ds is not val_ds
    train_paths = [r.image_path for r in train_ds.samples]
    val_paths = [r.image_path for r in val_ds.samples]
    test_paths = [r.image_path for r in test_ds.samples]

    assert train_paths == [r.image_path for r in loaders_b["train"].dataset.samples]
    assert val_paths == [r.image_path for r in loaders_b["val"].dataset.samples]
    assert len(train_paths) == 8 and len(val_paths) == 2
    assert set(train_paths).isdisjoint(val_paths)
    assert set(train_paths).isdisjoint(test_paths)
    assert set(val_paths).isdisjoint(test_paths)

    # Accessing val_dataset MUST NOT trigger train_photometric_transform
    _ = next(iter(loaders_a["val"]))
    assert call_counter["train_aug_calls"] == 0
    # Accessing train_dataset triggers train_photometric_transform
    batch_tr = next(iter(loaders_a["train"]))
    assert call_counter["train_aug_calls"] == len(batch_tr["category"])
    assert batch_tr["label"].sum().item() == 0

    # Passing photometric_transform directly to val/test is rejected
    with pytest.raises(ValueError, match="split='train'"):
        MVTecDataset(
            category="bottle",
            split="val",
            root=synthetic_mvtec,
            photometric_transform=bright_aug,
        )

    # Shape-changing transform inside train_photometric_transform is caught by runtime guard
    bad_loaders = create_dataloaders(
        category="bottle",
        root=synthetic_mvtec,
        batch_size=2,
        image_size=(64, 64),
        train_photometric_transform=lambda img: img.resize((32, 32)),
    )
    with pytest.raises(ValueError, match="changed spatial dimensions"):
        _ = next(iter(bad_loaders["train"]))


def test_val_ratio_zero_disables_val_and_blocks_calibration(synthetic_mvtec: Path) -> None:
    loaders = create_dataloaders(
        category="bottle",
        root=synthetic_mvtec,
        batch_size=4,
        val_ratio=0.0,
        image_size=(64, 64),
    )
    assert loaders["val"] is None
    assert len(loaders["train"].dataset) == 10

    with pytest.raises(ValueError, match="val_ratio=0.0"):
        MVTecDataset(category="bottle", split="val", root=synthetic_mvtec, val_ratio=0.0)

    with pytest.raises(ValueError, match="Validation-based threshold calibration"):
        calibrate_quantile_threshold(None, target_fpr=0.05)

    with pytest.raises(ValueError, match="empty"):
        calibrate_quantile_threshold([], target_fpr=0.05)


def test_mvtec_collate_single_vs_heterogeneous_native_sizes(synthetic_mvtec: Path) -> None:
    single_loaders = create_dataloaders(
        category="bottle",
        root=synthetic_mvtec,
        batch_size=4,
        image_size=(64, 64),
    )
    single_batch = next(iter(single_loaders["test"]))
    assert isinstance(single_batch["original_mask"], torch.Tensor)
    assert single_batch["original_mask"].shape == (4, 1, 120, 100)

    multi_loaders = create_dataloaders(
        category=["bottle", "grid"],
        root=synthetic_mvtec,
        batch_size=12,
        image_size=(64, 64),
        shuffle_train=False,
    )
    multi_batch = next(iter(multi_loaders["test"]))
    assert isinstance(multi_batch["original_mask"], list)
    assert len(multi_batch["original_mask"]) == 10  # 6 bottle + 4 grid test images
    shapes = [tuple(m.shape) for m in multi_batch["original_mask"]]
    assert (1, 120, 100) in shapes and (1, 160, 140) in shapes


def test_align_anomaly_map_uniform_and_heterogeneous_batches() -> None:
    """Explicit test: align_anomaly_map handles uniform and heterogeneous original_size targets."""
    # 1. Single 2D map bilinear check (continuous values preserved, not nearest-neighbor)
    coarse = np.array([[0.0, 1.0], [0.0, 1.0]], dtype=np.float32)
    aligned_2d = align_anomaly_map(coarse, target_size=(4, 4))
    assert isinstance(aligned_2d, np.ndarray)
    assert aligned_2d.dtype == np.float32
    assert aligned_2d.shape == (4, 4)
    # Bilinear produces intermediate values strictly between 0 and 1
    assert np.any((aligned_2d > 0.05) & (aligned_2d < 0.95))

    # 2. Torch tensor input with return_tensor=True and uniform batch target_size
    batch_t = torch.rand(3, 1, 32, 32, dtype=torch.float32)
    aligned_uniform = align_anomaly_map(batch_t, target_size=(120, 100), return_tensor=True)
    assert isinstance(aligned_uniform, torch.Tensor)
    assert aligned_uniform.shape == (3, 1, 120, 100)

    # 3. Heterogeneous batch targets (e.g., mixed-category batch["original_size"])
    batch_np = np.random.rand(2, 32, 32).astype(np.float32)
    orig_sizes = torch.tensor([[120, 100], [160, 140]], dtype=torch.long)

    aligned_list_np = align_anomaly_map(batch_np, target_size=orig_sizes, return_tensor=False)
    assert isinstance(aligned_list_np, list)
    assert len(aligned_list_np) == 2
    assert all(isinstance(x, np.ndarray) and x.dtype == np.float32 for x in aligned_list_np)
    assert aligned_list_np[0].shape == (120, 100)
    assert aligned_list_np[1].shape == (160, 140)

    aligned_list_t = align_anomaly_map(batch_np, target_size=orig_sizes, return_tensor=True)
    assert isinstance(aligned_list_t, list)
    assert all(isinstance(x, torch.Tensor) and x.dtype == torch.float32 for x in aligned_list_t)
    assert tuple(aligned_list_t[0].shape) == (120, 100)
    assert tuple(aligned_list_t[1].shape) == (160, 140)


def test_model_config_thresholds_and_json_roundtrip(tmp_path: Path) -> None:
    normal_val_scores = np.array([0.10, 0.15, 0.20, 0.25, 0.30], dtype=np.float32)
    aligned_val_maps = [np.full((120, 100), fill_value=float(s), dtype=np.float32) for s in normal_val_scores]

    thresholds = calibrate_threshold_config(
        model_name="autoencoder",
        category="bottle",
        normal_val_image_scores=normal_val_scores,
        normal_val_aligned_maps=aligned_val_maps,
        target_fpr=0.2,
        pixel_target_fpr=0.05,
        quantile_method="linear",
        comparison_op=">",
    )
    assert thresholds.image_threshold == pytest.approx(np.quantile(normal_val_scores, 0.8))
    assert thresholds.pixel_threshold is not None
    assert thresholds.image_threshold != thresholds.pixel_threshold
    assert thresholds.num_val_samples == 5
    assert thresholds.classify_image(thresholds.image_threshold) == "Normal"
    assert thresholds.classify_image(thresholds.image_threshold + 1e-4) == "Anomaly"

    # Comparison operator '>=' check
    ge_cfg = ThresholdConfig(
        model_name="padim",
        category="bottle",
        image_threshold=0.5,
        comparison_op=">=",
        num_val_samples=10,
    )
    assert ge_cfg.classify_image(0.5) == "Anomaly"
    assert ge_cfg.classify_image(0.499) == "Normal"

    preprocessing = PreprocessingConfig(
        image_size=(256, 256),
        center_crop=(224, 224),
        normalization="custom",
        normalization_mean=(0.5, 0.5, 0.5),
        normalization_std=(0.5, 0.5, 0.5),
        image_transform_config=[
            TransformSpec(
                transform_name="custom_normalization",
                parameters={"mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5]},
            )
        ],
        model_specific_preprocessing={"backbone_layers": ["layer2", "layer3"]},
    )
    cfg = ModelConfig(
        model_name="autoencoder",
        category="bottle",
        scoring_method="max_pixel_reconstruction_mse",
        preprocessing=preprocessing,
        thresholds=thresholds,
        hyperparameters={"latent_dim": 128, "lr": 1e-3, "epochs": 50},
    )

    saved = cfg.save_json(tmp_path / "bottle_config.json")
    reloaded = ModelConfig.load_json(saved)
    assert reloaded.to_dict() == cfg.to_dict()
    assert reloaded.preprocessing.final_size == (224, 224)

    amap = np.zeros((120, 100), dtype=np.float32)
    pred = PredictionResult(
        model_name="autoencoder",
        category="bottle",
        status="Normal",
        anomaly_score=0.12,
        anomaly_map=amap,
        anomaly_map_size=(120, 100),
        inference_time_ms=4.2,
        image_threshold=thresholds.image_threshold,
        pixel_threshold=thresholds.pixel_threshold,
    )
    assert pred.to_summary_dict()["anomaly_map_size"] == [120, 100]


def test_verify_dataset_script_exit_codes_on_critical_errors(synthetic_mvtec: Path) -> None:
    # Missing 13 categories -> must exit non-zero (1)
    rc = verify_main(["--dataset-root", str(synthetic_mvtec), "--no-write-docs"])
    assert rc == 1
