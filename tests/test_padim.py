"""Unit and artifact-reload tests for PaDiM."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from src.models import PredictionResult
from src.models.padim import (
    PaDiMConfig,
    PaDiMDetector,
    PaDiMFeatureExtractor,
    PaDiMModel,
    fit_padim_category,
    sample_channel_indices,
)


def _create_mini_mvtec(root: Path) -> Path:
    rng = np.random.default_rng(7)
    for i in range(6):
        arr = rng.integers(100, 140, size=(120, 100, 3), dtype=np.uint8)
        p = root / "bottle" / "train" / "good" / f"{i:03d}.png"
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(arr, mode="RGB").save(p)

    for i in range(2):
        arr = rng.integers(100, 140, size=(120, 100, 3), dtype=np.uint8)
        p = root / "bottle" / "test" / "good" / f"{i:03d}.png"
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(arr, mode="RGB").save(p)

    for i in range(2):
        arr = rng.integers(100, 140, size=(120, 100, 3), dtype=np.uint8)
        arr[30:70, 25:65, :] = 250
        mask = np.zeros((120, 100), dtype=np.uint8)
        mask[30:70, 25:65] = 255
        p_img = root / "bottle" / "test" / "broken_large" / f"{i:03d}.png"
        p_msk = root / "bottle" / "ground_truth" / "broken_large" / f"{i:03d}_mask.png"
        p_img.parent.mkdir(parents=True, exist_ok=True)
        p_msk.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(arr, mode="RGB").save(p_img)
        Image.fromarray(mask, mode="L").save(p_msk)
    return root


def test_feature_extractor_shapes_sampling_and_frozen_backbone() -> None:
    idx_a = sample_channel_indices(total_channels=448, reduced_dim=100, seed=42)
    idx_b = sample_channel_indices(total_channels=448, reduced_dim=100, seed=42)
    idx_c = sample_channel_indices(total_channels=448, reduced_dim=100, seed=99)

    assert idx_a.shape == (100,)
    assert torch.equal(idx_a, idx_b)
    assert not torch.equal(idx_a, idx_c)

    extractor = PaDiMFeatureExtractor(
        backbone_name="resnet18",
        layers=("layer1", "layer2", "layer3"),
        reduced_dim=100,
        seed=42,
        pretrained=False,
    )
    extractor.train()
    assert not extractor.backbone.training
    assert all(not p.requires_grad for p in extractor.backbone.parameters())

    x = torch.randn(2, 3, 256, 256)
    feats = extractor(x)
    assert feats.shape == (2, 100, 64, 64)


def test_gaussian_fitting_and_mahalanobis_directionality() -> None:
    torch.manual_seed(0)
    model = PaDiMModel(
        backbone="resnet18",
        layers=("layer1", "layer2", "layer3"),
        reduced_dim=32,
        eps=0.01,
        gaussian_sigma=4.0,
        seed=42,
        pretrained=False,
    )

    # Normal training images: smooth low-variance background
    train_batches = [torch.randn(4, 3, 128, 128) * 0.05 for _ in range(3)]
    stats = model.fit_from_batches(train_batches, device="cpu")
    assert stats["num_train_samples"] == 12
    assert stats["feature_map_hw"] == (32, 32)
    assert model.mean.shape == (1024, 32)
    assert model.inv_covariance.shape == (1024, 32, 32)
    assert torch.isfinite(model.inv_covariance).all()

    normal_test = torch.randn(1, 3, 128, 128) * 0.05
    anom_test = normal_test.clone()
    anom_test[:, :, 40:88, 40:88] += 10.0

    map_norm = model.compute_anomaly_map(normal_test)
    map_anom = model.compute_anomaly_map(anom_test)
    assert map_norm.shape == (1, 1, 128, 128)
    assert map_anom.shape == (1, 1, 128, 128)
    assert float(map_anom.max()) > float(map_norm.max())


def test_end_to_end_fit_save_reload_exact_prediction_parity(tmp_path: Path) -> None:
    mini_mvtec = _create_mini_mvtec(tmp_path / "mvtec")
    cfg = PaDiMConfig(
        backbone="resnet18",
        layers=("layer1", "layer2", "layer3"),
        reduced_dim=32,
        eps=0.01,
        gaussian_sigma=4.0,
        image_size=(128, 128),
        center_crop=None,
        batch_size=2,
        eval_batch_size=2,
        val_ratio=0.34,
        seed=42,
        pretrained=False,
    )

    ckpt_dir = tmp_path / "artifacts" / "bottle"
    detector, summary = fit_padim_category(
        category="bottle",
        cfg=cfg,
        dataset_root=mini_mvtec,
        artifact_dir=ckpt_dir,
        device="cpu",
        verbose=False,
    )
    assert summary["train_samples"] >= 2
    assert (ckpt_dir / "stats.pt").is_file()
    assert (ckpt_dir / "config.json").is_file()

    reloaded = PaDiMDetector.load(ckpt_dir, device="cpu")
    anom_img = mini_mvtec / "bottle" / "test" / "broken_large" / "000.png"
    norm_img = mini_mvtec / "bottle" / "test" / "good" / "000.png"

    pred_orig = detector.predict(anom_img)
    pred_rel = reloaded.predict(anom_img)
    assert isinstance(pred_rel, PredictionResult)
    assert pred_rel.model_name == "padim"
    assert pred_rel.category == "bottle"
    assert pred_rel.status in ("Normal", "Anomaly")
    assert pred_rel.anomaly_map.dtype == np.float32
    assert pred_rel.anomaly_map.shape == (120, 100)
    assert pred_rel.anomaly_map_size == (120, 100)
    assert pred_rel.inference_time_ms >= 0.0
    assert pred_rel.status == pred_orig.status
    assert abs(pred_rel.anomaly_score - pred_orig.anomaly_score) < 1e-4
    assert np.allclose(pred_rel.anomaly_map, pred_orig.anomaly_map, atol=1e-4)

    pred_norm = reloaded.predict(norm_img)
    assert pred_rel.anomaly_score > pred_norm.anomaly_score

    # Verify PIL, numpy, and tensor input support
    with Image.open(anom_img) as pil_img:
        pred_pil = reloaded.predict(pil_img)
        pred_np = reloaded.predict(np.asarray(pil_img.convert("RGB")))
    assert abs(pred_pil.anomaly_score - pred_rel.anomaly_score) < 1e-5
    assert abs(pred_np.anomaly_score - pred_rel.anomaly_score) < 1e-5

    tensor_in = torch.randn(3, 128, 128)
    pred_t = reloaded.predict(tensor_in, original_size=(120, 100))
    assert pred_t.anomaly_map.shape == (120, 100)
