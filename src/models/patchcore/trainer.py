"""Normal-only category training and validation-only threshold calibration for PatchCore."""

from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data import create_dataloaders
from src.models.base import ThresholdConfig, calibrate_threshold_config
from src.models.patchcore.config import (
    PATCHCORE_MODEL_NAME,
    PatchCoreConfig,
    validate_mvtec_category,
)
from src.models.patchcore.detector import PatchCoreDetector
from src.models.patchcore.feature_extractor import PatchCoreFeatureExtractor
from src.models.patchcore.memory_bank import PatchCoreMemoryBankBuilder


@torch.no_grad()
def calibrate_thresholds_on_val(
    detector: PatchCoreDetector,
    val_loader: DataLoader | None,
    target_fpr: float = 0.05,
    pixel_target_fpr: float | None = 0.01,
    quantile_method: str = "linear",
    comparison_op: str = ">",
) -> ThresholdConfig:
    """Calibrate per-(patchcore, category) thresholds strictly on normal validation images.

    Methodology & Limitations:
        Uses `calibrate_threshold_config` from `src/models/base.py` on `loaders["val"]`
        (disjoint normal-only images carved from `train/good`). Because `loaders["val"]`
        contains zero anomalous examples, the resulting quantile threshold estimates a
        nominal False Positive Rate bound on normal images/pixels rather than optimizing
        F1, recall, or class separation. Never touches `loaders["test"]`.
    """
    if val_loader is None or (
        hasattr(val_loader, "dataset") and len(val_loader.dataset) == 0
    ):
        raise ValueError(
            "Validation-based threshold calibration requires a non-empty normal validation "
            "DataLoader (val_ratio > 0.0). Never substitute test data."
        )

    val_image_scores: list[float] = []
    val_aligned_maps: list[np.ndarray] | None = (
        [] if pixel_target_fpr is not None else None
    )

    for batch in val_loader:
        labels = batch["label"]
        if (labels != 0).any():
            raise ValueError(
                "Threshold calibration requires normal validation images only (label == 0)."
            )
        cats = batch["category"]
        if any(c != detector.category for c in cats):
            raise ValueError(
                f"Validation batch category mismatch for '{detector.category}': {set(cats)}."
            )

        imgs = batch["image"].to(detector.device, non_blocking=True)
        orig_sizes = batch["original_size"]
        out = detector.scorer.score_batch(
            images=imgs,
            target_size=orig_sizes,
            smooth_at_size=detector.config.preprocessing.final_size,
            measure_memory=False,
        )

        val_image_scores.extend(float(s) for s in out.image_scores)
        if val_aligned_maps is not None:
            if isinstance(out.anomaly_maps, np.ndarray):
                for i in range(out.anomaly_maps.shape[0]):
                    val_aligned_maps.append(
                        np.ascontiguousarray(out.anomaly_maps[i], dtype=np.float32)
                    )
            else:
                for amap in out.anomaly_maps:
                    val_aligned_maps.append(
                        np.ascontiguousarray(amap, dtype=np.float32)
                    )

    thresholds = calibrate_threshold_config(
        model_name=PATCHCORE_MODEL_NAME,
        category=detector.category,
        normal_val_image_scores=val_image_scores,
        normal_val_aligned_maps=val_aligned_maps,
        target_fpr=target_fpr,
        pixel_target_fpr=pixel_target_fpr,
        quantile_method=quantile_method,
        comparison_op=comparison_op,  # type: ignore[arg-type]
        pixel_alignment_resolution="original_size",
    )
    detector.update_thresholds(thresholds)
    return thresholds


def train_patchcore_category(
    category: str,
    cfg: PatchCoreConfig | None = None,
    dataset_root: str | Path | None = None,
    artifact_dir: str | Path | None = None,
    device: str | torch.device | None = None,
    feature_extractor: PatchCoreFeatureExtractor | None = None,
    verbose: bool = True,
) -> tuple[PatchCoreDetector, dict[str, Any]]:
    """Build a category-specific PatchCore memory bank and calibrate normal-only thresholds.

    Guarantees:
    - Uses `create_dataloaders(..., include_original_mask=False)` strictly on `train` and `val`
      (`loaders["test"]` is never accessed here).
    - Keeps raw patch embeddings on CPU incrementally during collection and clears temporary
      buffers/GPU cache between stages.
    - Persists `memory_bank.pt` + `config.json` to `artifact_dir` when provided.
    """
    valid_cat = validate_mvtec_category(category)
    cfg = cfg if cfg is not None else PatchCoreConfig()
    target_device = torch.device(
        device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    loaders = create_dataloaders(
        category=valid_cat,
        root=dataset_root,
        batch_size=cfg.batch_size,
        eval_batch_size=cfg.eval_batch_size,
        val_ratio=cfg.val_ratio,
        seed=cfg.seed,
        image_size=cfg.image_size,
        center_crop=cfg.center_crop,
        normalization=cfg.normalization,
        include_original_mask=False,  # Train/val masks are all zeros; original_size stays available
        num_workers=cfg.num_workers,
        pin_memory=(target_device.type == "cuda"),
        shuffle_train=False,
    )
    train_loader = loaders["train"]
    val_loader = loaders["val"]
    assert train_loader is not None

    extractor = (
        feature_extractor
        if feature_extractor is not None
        else PatchCoreFeatureExtractor(config=cfg.feature_config)
    )
    extractor = extractor.to(target_device)
    extractor.eval()

    if target_device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(target_device)
        torch.cuda.synchronize(target_device)

    total_start = time.perf_counter()

    # Step 1: Incremental normal-only patch extraction onto CPU
    ext_start = time.perf_counter()
    builder = PatchCoreMemoryBankBuilder(
        category=valid_cat,
        feature_extractor=extractor,
        coreset_config=cfg.coreset_config,
        device=target_device,
    )
    builder.add_dataloader(train_loader)
    if target_device.type == "cuda":
        torch.cuda.synchronize(target_device)
    extract_duration_s = time.perf_counter() - ext_start

    # Step 2: Coreset selection -> CPU-backed category MemoryBank (releases raw chunks)
    bank = builder.build(release_collected=True)
    if target_device.type == "cuda":
        torch.cuda.empty_cache()

    detector = PatchCoreDetector.from_config(
        category=valid_cat,
        memory_bank=bank,
        feature_extractor=extractor,
        patchcore_config=cfg,
        thresholds=None,
        extra_hyperparameters={
            "memory_bank_metadata": bank.metadata.to_dict(),
            "extract_duration_s": round(extract_duration_s, 4),
        },
        device=target_device,
    )

    # Step 3: Optional normal-only validation threshold calibration (never touches test)
    cal_start = time.perf_counter()
    thresholds: ThresholdConfig | None = None
    if cfg.val_ratio > 0.0 and val_loader is not None:
        thresholds = calibrate_thresholds_on_val(
            detector=detector,
            val_loader=val_loader,
            target_fpr=cfg.target_fpr,
            pixel_target_fpr=cfg.pixel_target_fpr,
            quantile_method=cfg.quantile_method,
            comparison_op=cfg.comparison_op,
        )
    calibration_duration_s = time.perf_counter() - cal_start

    if target_device.type == "cuda":
        torch.cuda.synchronize(target_device)
        peak_vram_mb = float(torch.cuda.max_memory_allocated(target_device) / (1024**2))
    else:
        peak_vram_mb = 0.0

    total_duration_s = time.perf_counter() - total_start

    detector.config.hyperparameters.update(
        {
            "num_val_images": len(val_loader.dataset) if val_loader is not None else 0,
            "calibration_duration_s": round(calibration_duration_s, 4),
            "total_build_duration_s": round(total_duration_s, 4),
            "peak_gpu_memory_mb": round(peak_vram_mb, 2),
        }
    )

    if artifact_dir is not None:
        detector.save(artifact_dir)

    summary = {
        "category": valid_cat,
        "num_train_images": bank.metadata.num_train_images,
        "num_val_images": len(val_loader.dataset) if val_loader is not None else 0,
        "original_num_patches": bank.metadata.original_num_patches,
        "selected_num_patches": bank.metadata.selected_num_patches,
        "feature_dim": bank.metadata.feature_dim,
        "coreset_ratio": bank.metadata.coreset_ratio,
        "selection_method": bank.metadata.selection_method,
        "memory_mb": bank.metadata.memory_mb,
        "original_memory_mb": bank.metadata.original_memory_mb,
        "extract_duration_s": round(extract_duration_s, 4),
        "selection_duration_s": round(bank.metadata.selection_duration_s, 4),
        "calibration_duration_s": round(calibration_duration_s, 4),
        "total_build_duration_s": round(total_duration_s, 4),
        "peak_gpu_memory_mb": round(peak_vram_mb, 2),
        "image_threshold": thresholds.image_threshold if thresholds is not None else None,
        "pixel_threshold": thresholds.pixel_threshold if thresholds is not None else None,
    }

    if verbose:
        print(
            f"[{valid_cat}] built memory bank {bank.shape} "
            f"({bank.metadata.memory_mb:.2f} MB from {bank.metadata.original_num_patches} patches) | "
            f"ext={extract_duration_s:.2f}s sel={bank.metadata.selection_duration_s:.2f}s "
            f"cal={calibration_duration_s:.2f}s | peak_vram={peak_vram_mb:.1f}MB | "
            f"img_thresh={summary['image_threshold']}",
            flush=True,
        )

    gc.collect()
    return detector, summary
