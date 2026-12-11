"""Real-MVTec AD integration tests for PatchCore (Phase 5: train/val/save/load only).

Uses `$MVTEC_ROOT` or `./mvtec_anomaly_detection` when available, and skips cleanly
in CI environments without the dataset. Strictly uses `train/good` and `val` only;
never evaluates or touches `test/` images.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from src.data import create_dataloaders, resolve_dataset_root
from src.models import PredictionResult
from src.models.patchcore import (
    DEFAULT_ARTIFACTS_ROOT,
    CoresetConfig,
    NearestNeighborConfig,
    PatchCoreConfig,
    PatchCoreDetector,
    PatchFeatureConfig,
    compute_macro_average,
    evaluate_patchcore_category,
    save_representative_samples,
    train_patchcore_category,
)

DATASET_ROOT = resolve_dataset_root()

pytestmark = pytest.mark.skipif(
    not DATASET_ROOT.is_dir(),
    reason=(
        f"Local MVTec AD dataset not found at '{DATASET_ROOT.resolve()}'. "
        "Set MVTEC_ROOT to run real-dataset PatchCore integration tests."
    ),
)


def test_real_mvtec_toothbrush_train_val_save_reload_without_test_leakage(
    tmp_path: Path,
) -> None:
    artifact_dir = tmp_path / "artifacts" / "patchcore" / "toothbrush"
    device = "cuda" if torch.cuda.is_available() else "cpu"

    cfg = PatchCoreConfig(
        image_size=(256, 256),
        center_crop=(224, 224),
        normalization="imagenet",
        val_ratio=0.2,
        seed=42,
        batch_size=8,
        eval_batch_size=8,
        feature_config=PatchFeatureConfig(
            backbone_name="wide_resnet50_2",
            weights_name="IMAGENET1K_V1",
            layers=("layer2", "layer3"),
            aggregation_mode="patchcore",
        ),
        coreset_config=CoresetConfig(
            method="approx_greedy",
            coreset_ratio=0.10,
            seed=42,
            projection_dim=128,
            selection_device=device,
            chunk_size=65536,
        ),
        nn_config=NearestNeighborConfig(
            backend="torch",
            device=device,
            keep_memory_on_cpu=True,
        ),
        target_fpr=0.05,
        pixel_target_fpr=0.01,
    )

    detector, summary = train_patchcore_category(
        category="toothbrush",
        cfg=cfg,
        dataset_root=DATASET_ROOT,
        artifact_dir=artifact_dir,
        device=device,
        verbose=False,
    )

    assert summary["num_train_images"] == 48
    assert summary["num_val_images"] == 12
    assert summary["original_num_patches"] == 48 * 784
    assert summary["selected_num_patches"] == 3763
    assert summary["feature_dim"] == 1024
    assert summary["image_threshold"] is not None
    assert summary["pixel_threshold"] is not None

    # Pretrained weights are NOT duplicated inside memory_bank.pt (~14.7 MB artifact)
    ckpt = torch.load(artifact_dir / "memory_bank.pt", map_location="cpu", weights_only=True)
    assert ckpt["has_backbone_state_dict"] is False
    assert ckpt["backbone_state_dict"] is None
    assert (artifact_dir / "memory_bank.pt").stat().st_size < 20 * 1024 * 1024

    # Reload strictly from disk (CPU and active device) and check parity on a normal val image
    reloaded = PatchCoreDetector.load(artifact_dir, device=device, map_location="cpu")
    val_loader = create_dataloaders(
        category="toothbrush",
        root=DATASET_ROOT,
        batch_size=4,
        image_size=(256, 256),
        center_crop=(224, 224),
        normalization="imagenet",
        val_ratio=0.2,
        seed=42,
        include_original_mask=False,
    )["val"]
    assert val_loader is not None
    val_img_path = val_loader.dataset.samples[0].image_path

    pred_before = detector.predict(val_img_path)
    pred_after = reloaded.predict(val_img_path)

    assert isinstance(pred_after, PredictionResult)
    assert pred_after.model_name == "patchcore"
    assert pred_after.category == "toothbrush"
    assert pred_after.anomaly_map.shape == (1024, 1024)
    assert pred_after.anomaly_map.dtype == np.float32
    assert np.isfinite(pred_after.anomaly_score)
    assert np.all(np.isfinite(pred_after.anomaly_map))
    assert pred_after.anomaly_score == pytest.approx(pred_before.anomaly_score, rel=1e-4, abs=1e-5)
    assert np.allclose(pred_after.anomaly_map, pred_before.anomaly_map, rtol=1e-4, atol=1e-5)


def test_real_mvtec_toothbrush_end_to_end_evaluation_and_sample_export(
    tmp_path: Path,
) -> None:
    artifact_dir = tmp_path / "artifacts" / "patchcore" / "toothbrush"
    device = "cuda" if torch.cuda.is_available() else "cpu"

    cfg = PatchCoreConfig(
        image_size=(256, 256),
        center_crop=(224, 224),
        normalization="imagenet",
        val_ratio=0.2,
        seed=42,
        batch_size=8,
        eval_batch_size=8,
        coreset_config=CoresetConfig(
            method="approx_greedy",
            coreset_ratio=0.10,
            seed=42,
            projection_dim=128,
            selection_device=device,
            chunk_size=65536,
        ),
        nn_config=NearestNeighborConfig(
            backend="torch",
            device=device,
            keep_memory_on_cpu=True,
        ),
    )

    _, _ = train_patchcore_category(
        category="toothbrush",
        cfg=cfg,
        dataset_root=DATASET_ROOT,
        artifact_dir=artifact_dir,
        device=device,
        verbose=False,
    )
    reloaded = PatchCoreDetector.load(artifact_dir, device=device, map_location="cpu")

    metrics = evaluate_patchcore_category(
        detector=reloaded,
        category="toothbrush",
        dataset_root=DATASET_ROOT,
        eval_batch_size=8,
        warmup_runs=1,
        record_pixel_metrics=True,
    )

    assert metrics["category"] == "toothbrush"
    assert metrics["test_samples"] == 42
    assert metrics["test_normal"] == 12
    assert metrics["test_anomalous"] == 30
    assert 0.85 <= metrics["image_auroc"] <= 1.0
    assert 0.85 <= metrics["pixel_auroc"] <= 1.0
    for key in (
        "image_precision",
        "image_recall",
        "image_f1",
        "pixel_precision",
        "pixel_recall",
        "pixel_f1",
    ):
        assert metrics[key] is not None
        assert 0.0 <= metrics[key] <= 1.0
    assert metrics["inference_time_ms"] > 0.0
    assert "good" in metrics["per_defect_breakdown"]
    assert "defective" in metrics["per_defect_breakdown"]

    macro = compute_macro_average([metrics])
    assert macro["num_categories"] == 1
    assert macro["image_auroc"] == metrics["image_auroc"]

    with pytest.raises(ValueError, match="does not match evaluation category"):
        evaluate_patchcore_category(
            detector=reloaded,
            category="bottle",
            dataset_root=DATASET_ROOT,
            record_pixel_metrics=False,
        )

    out_fig = tmp_path / "samples" / "toothbrush_samples.png"
    sample_info = save_representative_samples(
        detector=reloaded,
        category="toothbrush",
        dataset_root=DATASET_ROOT,
        out_path=out_fig,
    )
    assert out_fig.is_file() and out_fig.stat().st_size > 10_000
    assert len(sample_info["samples"]) >= 3
    for rec in sample_info["samples"]:
        assert np.isfinite(rec["anomaly_score"])
        assert rec["anomaly_map_size"] == [1024, 1024]


@pytest.mark.parametrize(
    ("category", "expected_hw"),
    [
        ("bottle", (900, 900)),
        ("carpet", (1024, 1024)),
        ("screw", (1024, 1024)),
    ],
)
def test_real_mvtec_reloaded_artifacts_diverse_modalities(
    category: str,
    expected_hw: tuple[int, int],
) -> None:
    artifact_dir = DEFAULT_ARTIFACTS_ROOT / category
    if not (artifact_dir / "memory_bank.pt").is_file():
        pytest.skip(f"Prebuilt artifact not present at {artifact_dir}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    reloaded = PatchCoreDetector.load(artifact_dir, device=device, map_location="cpu")

    test_good_dir = DATASET_ROOT / category / "test" / "good"
    sample_path = sorted(test_good_dir.glob("*.png"))[0]
    pred = reloaded.predict(sample_path)

    assert isinstance(pred, PredictionResult)
    assert pred.model_name == "patchcore"
    assert pred.category == category
    assert pred.status in ("Normal", "Anomaly")
    assert np.isfinite(pred.anomaly_score)
    assert pred.anomaly_map.shape == expected_hw
    assert pred.anomaly_map.dtype == np.float32
    assert np.all(np.isfinite(pred.anomaly_map))
    assert pred.inference_time_ms > 0.0
