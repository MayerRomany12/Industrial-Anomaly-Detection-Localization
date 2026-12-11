"""Per-category PaDiM fitting, validation threshold calibration, and test evaluation."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score
from torch.utils.data import DataLoader

from src.data import create_dataloaders
from src.data.constants import IMAGENET_MEAN, IMAGENET_STD
from src.data.transforms import align_anomaly_map
from src.models.base import (
    ModelConfig,
    PreprocessingConfig,
    ThresholdConfig,
    calibrate_threshold_config,
)
from src.models.padim.detector import (
    PADIM_MODEL_NAME,
    PADIM_SCORING_METHOD,
    PaDiMDetector,
)
from src.models.padim.model import PaDiMConfig, PaDiMModel


def build_padim_preprocessing_config(cfg: PaDiMConfig) -> PreprocessingConfig:
    """Build declarative `PreprocessingConfig` persisted in `config.json`."""
    return PreprocessingConfig(
        image_size=cfg.image_size,
        center_crop=cfg.center_crop,
        normalization="imagenet",
        normalization_mean=IMAGENET_MEAN,
        normalization_std=IMAGENET_STD,
        model_specific_preprocessing={
            "backbone": cfg.backbone,
            "layers": list(cfg.layers),
            "reduced_dim": cfg.reduced_dim,
            "eps": cfg.eps,
            "gaussian_sigma": cfg.gaussian_sigma,
            "seed": cfg.seed,
            "pretrained": cfg.pretrained,
        },
    )


@torch.no_grad()
def calibrate_thresholds_on_val(
    model: PaDiMModel,
    val_loader: DataLoader,
    category: str,
    cfg: PaDiMConfig,
    device: torch.device,
) -> ThresholdConfig:
    """Calibrate per-(padim, category) `image_threshold` and `pixel_threshold` strictly on `val`."""
    model.eval()
    val_image_scores: list[float] = []
    val_aligned_maps: list[np.ndarray] = []

    for batch in val_loader:
        x = batch["image"].to(device, non_blocking=True)
        amaps = model.compute_anomaly_map(x)
        aligned = align_anomaly_map(
            amaps.squeeze(1),
            target_size=batch["original_size"],
            return_tensor=False,
        )
        if isinstance(aligned, np.ndarray):
            aligned_list = [aligned] if aligned.ndim == 2 else [aligned[i] for i in range(aligned.shape[0])]
        else:
            aligned_list = list(aligned)

        for amap in aligned_list:
            val_image_scores.append(float(np.max(amap)))
            val_aligned_maps.append(amap)

    return calibrate_threshold_config(
        model_name=PADIM_MODEL_NAME,
        category=category,
        normal_val_image_scores=val_image_scores,
        normal_val_aligned_maps=val_aligned_maps,
        target_fpr=cfg.target_fpr,
        pixel_target_fpr=cfg.pixel_target_fpr,
        quantile_method="linear",
        comparison_op=">",
        pixel_alignment_resolution="original_size",
    )


def fit_padim_category(
    category: str,
    cfg: PaDiMConfig,
    dataset_root: str | Path | None = None,
    artifact_dir: str | Path | None = None,
    device: str | torch.device | None = None,
    verbose: bool = True,
) -> tuple[PaDiMDetector, dict[str, Any]]:
    """Fit PaDiM Gaussian distributions on normal `train`, calibrate on `val`, and save."""
    resolved_device = torch.device(
        device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    loaders = create_dataloaders(
        category=category,
        root=dataset_root,
        batch_size=cfg.batch_size,
        eval_batch_size=cfg.eval_batch_size,
        val_ratio=cfg.val_ratio,
        seed=cfg.seed,
        image_size=cfg.image_size,
        center_crop=cfg.center_crop,
        normalization="imagenet",
        include_original_mask=True,
        num_workers=0,
        shuffle_train=False,
    )
    train_loader = loaders["train"]
    val_loader = loaders["val"]
    assert train_loader is not None
    if val_loader is None:
        raise ValueError("PaDiM calibration requires val_ratio > 0.0 (normal validation split).")

    model = PaDiMModel(
        backbone=cfg.backbone,
        layers=cfg.layers,
        reduced_dim=cfg.reduced_dim,
        eps=cfg.eps,
        gaussian_sigma=cfg.gaussian_sigma,
        seed=cfg.seed,
        pretrained=cfg.pretrained,
    ).to(resolved_device)

    if resolved_device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(resolved_device)
        torch.cuda.synchronize(resolved_device)

    t0 = time.perf_counter()
    fit_stats = model.fit_from_batches(train_loader, device=resolved_device)
    if resolved_device.type == "cuda":
        torch.cuda.synchronize(resolved_device)
    fit_duration_s = time.perf_counter() - t0

    thresholds = calibrate_thresholds_on_val(
        model=model,
        val_loader=val_loader,
        category=category,
        cfg=cfg,
        device=resolved_device,
    )

    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(resolved_device) / (1024**2))
        if resolved_device.type == "cuda"
        else 0.0
    )

    model_config = ModelConfig(
        model_name=PADIM_MODEL_NAME,
        category=category,
        scoring_method=PADIM_SCORING_METHOD,
        preprocessing=build_padim_preprocessing_config(cfg),
        thresholds=thresholds,
        hyperparameters=cfg.to_hyperparameters_dict(),
    )
    detector = PaDiMDetector(model=model, config=model_config, device=resolved_device)

    if artifact_dir is not None:
        detector.save(artifact_dir)

    summary = {
        "category": category,
        "train_samples": len(train_loader.dataset),
        "val_samples": len(val_loader.dataset),
        "feature_map_hw": list(fit_stats["feature_map_hw"]),
        "num_positions": fit_stats["num_positions"],
        "reduced_dim": fit_stats["reduced_dim"],
        "fit_duration_s": round(fit_duration_s, 3),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "image_threshold": thresholds.image_threshold,
        "pixel_threshold": thresholds.pixel_threshold,
    }
    if verbose:
        print(
            f"[{category}] Fitted N={summary['train_samples']} normal imgs "
            f"(grid={summary['feature_map_hw'][0]}x{summary['feature_map_hw'][1]}, "
            f"d={summary['reduced_dim']}) in {summary['fit_duration_s']:.2f}s | "
            f"img_thresh={summary['image_threshold']:.4f} | "
            f"pix_thresh={summary['pixel_threshold']:.4f} | "
            f"VRAM={summary['peak_vram_mb']:.1f}MB",
            flush=True,
        )
    return detector, summary


@torch.inference_mode()
def evaluate_padim_category(
    detector: PaDiMDetector,
    category: str,
    dataset_root: str | Path | None = None,
    eval_batch_size: int = 16,
    warmup_runs: int = 5,
) -> dict[str, Any]:
    """Evaluate a reloaded `PaDiMDetector` strictly on `loaders["test"]`."""
    geom = detector.config.preprocessing.to_geometric_config()
    loaders = create_dataloaders(
        category=category,
        root=dataset_root,
        batch_size=eval_batch_size,
        eval_batch_size=eval_batch_size,
        val_ratio=float(detector.config.hyperparameters.get("val_ratio", 0.2)),
        seed=int(detector.config.hyperparameters.get("seed", 42)),
        geometric=geom,
        normalization=detector.config.preprocessing.normalization,
        include_original_mask=True,
        num_workers=0,
    )
    test_loader = loaders["test"]
    assert test_loader is not None

    image_labels: list[int] = []
    image_scores: list[float] = []
    image_preds: list[int] = []
    pixel_targets: list[np.ndarray] = []
    pixel_scores: list[np.ndarray] = []

    sample_x = next(iter(test_loader))["image"][:1].to(detector.device)
    for _ in range(warmup_runs):
        _ = detector.model.compute_anomaly_map(sample_x)
    if detector.device.type == "cuda":
        torch.cuda.synchronize(detector.device)

    latencies_ms: list[float] = []
    for batch in test_loader:
        imgs = batch["image"]
        labels = batch["label"].tolist()
        orig_sizes = batch["original_size"]
        orig_masks = batch["original_mask"]

        for i in range(imgs.shape[0]):
            target_hw = (int(orig_sizes[i, 0].item()), int(orig_sizes[i, 1].item()))
            pred = detector.predict(imgs[i], original_size=target_hw)
            latencies_ms.append(pred.inference_time_ms)

            image_labels.append(int(labels[i]))
            image_scores.append(pred.anomaly_score)
            image_preds.append(1 if pred.status == "Anomaly" else 0)

            gt_mask = orig_masks[i].squeeze(0).numpy()
            pixel_targets.append((gt_mask > 0.5).astype(np.uint8).ravel())
            pixel_scores.append(pred.anomaly_map.astype(np.float32).ravel())

    y_img = np.asarray(image_labels, dtype=np.int32)
    s_img = np.asarray(image_scores, dtype=np.float64)
    p_img = np.asarray(image_preds, dtype=np.int32)

    image_auroc = float(roc_auc_score(y_img, s_img))
    img_prec, img_rec, img_f1, _ = precision_recall_fscore_support(
        y_img, p_img, average="binary", zero_division=0
    )

    y_pix = np.concatenate(pixel_targets)
    s_pix = np.concatenate(pixel_scores)
    pixel_auroc = float(roc_auc_score(y_pix, s_pix))

    pix_prec = pix_rec = pix_f1 = None
    if detector.config.thresholds.pixel_threshold is not None:
        if detector.config.thresholds.comparison_op == ">":
            p_pix = (s_pix > detector.config.thresholds.pixel_threshold).astype(np.uint8)
        else:
            p_pix = (s_pix >= detector.config.thresholds.pixel_threshold).astype(np.uint8)
        pp, pr, pf, _ = precision_recall_fscore_support(
            y_pix, p_pix, average="binary", zero_division=0
        )
        pix_prec, pix_rec, pix_f1 = float(pp), float(pr), float(pf)

    return {
        "category": category,
        "test_samples": int(len(y_img)),
        "test_normal": int((y_img == 0).sum()),
        "test_anomalous": int((y_img == 1).sum()),
        "image_auroc": round(image_auroc, 6),
        "pixel_auroc": round(pixel_auroc, 6),
        "image_precision": round(float(img_prec), 6),
        "image_recall": round(float(img_rec), 6),
        "image_f1": round(float(img_f1), 6),
        "pixel_precision": round(pix_prec, 6) if pix_prec is not None else None,
        "pixel_recall": round(pix_rec, 6) if pix_rec is not None else None,
        "pixel_f1": round(pix_f1, 6) if pix_f1 is not None else None,
        "inference_time_ms": round(float(np.mean(latencies_ms)), 3),
        "inference_time_std_ms": round(float(np.std(latencies_ms)), 3),
        "device": str(detector.device),
        "batch_size_eval": 1,
    }
