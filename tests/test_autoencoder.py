"""Unit and checkpoint-reload parity tests for ConvAutoencoder."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from src.models import PredictionResult
from src.models.autoencoder import (
    AutoencoderDetector,
    AutoencoderTrainConfig,
    ConvAutoencoder,
    compute_image_anomaly_score,
    compute_ssim_map,
    evaluate_autoencoder_category,
    predict_image,
    train_autoencoder_category,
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


def test_conv_autoencoder_shapes_and_output_range() -> None:
    model = ConvAutoencoder(in_channels=3, base_channels=16, latent_channels=32, dropout=0.1)
    x = torch.rand(2, 3, 256, 256)

    z = model.encode(x)
    assert z.shape == (2, 32, 8, 8)

    x_hat = model(x)
    assert x_hat.shape == (2, 3, 256, 256)
    assert float(x_hat.min().item()) >= 0.0
    assert float(x_hat.max().item()) <= 1.0

    amap, recon = model.compute_anomaly_map(x)
    assert amap.shape == (2, 1, 256, 256)
    assert recon.shape == (2, 3, 256, 256)
    assert float(amap.min().item()) >= 0.0


def test_ssim_directionality_and_gradient_flow() -> None:
    x = torch.rand(2, 3, 64, 64)
    identical = compute_ssim_map(x, x)
    assert float(identical.mean().item()) == pytest.approx(1.0, abs=1e-4)

    corrupted = (1.0 - x).clamp(0.0, 1.0)
    diff_ssim = compute_ssim_map(x, corrupted)
    assert float(diff_ssim.mean().item()) < float(identical.mean().item())

    model = ConvAutoencoder(in_channels=3, base_channels=8, latent_channels=16, dropout=0.0)
    before = [p.detach().clone() for p in model.parameters()]
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x_hat = model(x)
    losses = model.compute_losses(x, x_hat, l1_weight=0.5, ssim_weight=0.5)
    losses["loss_total"].backward()
    opt.step()

    assert any(not torch.equal(a, b) for a, b in zip(before, model.parameters()))


def test_anomaly_score_directionality_and_val_ratio_guardrail(tmp_path: Path) -> None:
    low_map = np.full((64, 64), 0.02, dtype=np.float32)
    high_map = low_map.copy()
    high_map[20:30, 20:30] = 0.85

    assert compute_image_anomaly_score(high_map, topk_ratio=0.005) > compute_image_anomaly_score(
        low_map, topk_ratio=0.005
    )

    mini_mvtec = _create_mini_mvtec(tmp_path / "mvtec")
    cfg = AutoencoderTrainConfig(val_ratio=0.0, epochs=1)
    with pytest.raises(ValueError, match="val_ratio"):
        train_autoencoder_category(
            category="bottle",
            cfg=cfg,
            dataset_root=mini_mvtec,
            device="cpu",
            verbose=False,
        )


def test_end_to_end_train_save_reload_exact_prediction_parity(tmp_path: Path) -> None:
    mini_mvtec = _create_mini_mvtec(tmp_path / "mvtec")
    cfg = AutoencoderTrainConfig(
        image_size=(64, 64),
        base_channels=8,
        latent_channels=16,
        dropout=0.1,
        batch_size=2,
        eval_batch_size=2,
        epochs=3,
        patience=5,
        val_ratio=0.34,
        seed=42,
        use_amp=False,
    )
    ckpt_dir = tmp_path / "ckpt_bottle"
    detector, summary = train_autoencoder_category(
        category="bottle",
        cfg=cfg,
        dataset_root=mini_mvtec,
        artifact_dir=ckpt_dir,
        device="cpu",
        verbose=False,
    )

    assert (ckpt_dir / "checkpoint.pt").is_file()
    assert (ckpt_dir / "config.json").is_file()
    assert detector.config.preprocessing.normalization == "zero_one"
    assert detector.config.thresholds.image_threshold is not None
    assert detector.config.thresholds.pixel_threshold is not None
    assert summary["epochs_ran"] == 3
    assert 1 <= summary["best_epoch"] <= 3

    reloaded = AutoencoderDetector.load(ckpt_dir, device="cpu")
    assert reloaded.config.to_dict() == detector.config.to_dict()

    sample_path = mini_mvtec / "bottle" / "test" / "broken_large" / "000.png"
    pred_before = detector.predict(sample_path)
    pred_after = reloaded.predict(sample_path)
    pred_helper = predict_image(sample_path, artifact_dir=ckpt_dir, device="cpu")

    assert isinstance(pred_after, PredictionResult)
    assert pred_after.model_name == "autoencoder"
    assert pred_after.category == "bottle"
    assert pred_after.anomaly_map.dtype == np.float32
    assert pred_after.anomaly_map.shape == (120, 100)
    assert pred_after.anomaly_map_size == (120, 100)
    assert pred_after.status == pred_before.status == pred_helper.status
    assert pred_after.anomaly_score == pytest.approx(pred_before.anomaly_score, rel=1e-5, abs=1e-6)
    assert np.allclose(pred_after.anomaly_map, pred_before.anomaly_map, rtol=1e-5, atol=1e-6)

    # Also verify evaluation pipeline end-to-end
    metrics = evaluate_autoencoder_category(
        detector=reloaded,
        category="bottle",
        dataset_root=mini_mvtec,
        eval_batch_size=2,
        warmup_runs=1,
    )
    assert metrics["category"] == "bottle"
    assert metrics["test_samples"] == 4
    assert 0.0 <= metrics["image_auroc"] <= 1.0
    assert 0.0 <= metrics["pixel_auroc"] <= 1.0
    assert metrics["inference_time_ms"] >= 0.0
