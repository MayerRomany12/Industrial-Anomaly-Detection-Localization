"""Real-MVTec test evaluation, sample visualization, and controlled ablations for PatchCore."""

from __future__ import annotations

import gc
import math
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from scipy import ndimage
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score

from src.data import MVTEC_CATEGORIES, MVTecDataset, create_dataloaders, resolve_categories
from src.models.patchcore.anomaly_map import ScoringConfig
from src.models.patchcore.config import PatchCoreConfig, validate_mvtec_category
from src.models.patchcore.coreset import CoresetConfig
from src.models.patchcore.detector import PatchCoreDetector
from src.models.patchcore.feature_extractor import (
    PatchCoreFeatureExtractor,
    PatchFeatureConfig,
)
from src.models.patchcore.memory_bank import (
    PatchCoreMemoryBank,
    PatchCoreMemoryBankBuilder,
)
from src.models.patchcore.trainer import (
    calibrate_thresholds_on_val,
    train_patchcore_category,
)


def _compute_per_defect_breakdown(
    image_labels: list[int],
    image_scores: list[float],
    image_preds: list[int],
    defect_types: list[str],
    gt_area_fractions: list[float],
    latencies_ms: list[float],
) -> dict[str, dict[str, Any]]:
    """Summarize test-set predictions broken down by normal (`good`) vs each defect type."""
    y_arr = np.asarray(image_labels, dtype=np.int32)
    s_arr = np.asarray(image_scores, dtype=np.float64)
    p_arr = np.asarray(image_preds, dtype=np.int32)
    area_arr = np.asarray(gt_area_fractions, dtype=np.float64)
    lat_arr = np.asarray(latencies_ms, dtype=np.float64)
    defect_arr = np.asarray(defect_types, dtype=object)

    normal_mask = y_arr == 0
    normal_scores = s_arr[normal_mask]

    ordered_defects = sorted({str(d) for d in defect_types}, key=lambda d: (0 if d == "good" else 1, d))
    breakdown: dict[str, dict[str, Any]] = {}
    for dtype in ordered_defects:
        idx = defect_arr == dtype
        sub_scores = s_arr[idx]
        sub_preds = p_arr[idx]
        sub_areas = area_arr[idx]
        sub_lats = lat_arr[idx]

        auroc_vs_good: float | None = None
        if dtype != "good" and normal_scores.size > 0 and sub_scores.size > 0:
            pair_y = np.concatenate(
                [
                    np.zeros(normal_scores.shape[0], dtype=np.int32),
                    np.ones(sub_scores.shape[0], dtype=np.int32),
                ]
            )
            pair_s = np.concatenate([normal_scores, sub_scores])
            auroc_vs_good = round(float(roc_auc_score(pair_y, pair_s)), 6)

        breakdown[dtype] = {
            "count": int(idx.sum()),
            "is_anomalous": bool(dtype != "good"),
            "mean_score": round(float(np.mean(sub_scores)), 6),
            "std_score": round(float(np.std(sub_scores)), 6),
            "min_score": round(float(np.min(sub_scores)), 6),
            "max_score": round(float(np.max(sub_scores)), 6),
            "predicted_anomaly_rate": round(float(np.mean(sub_preds)), 6),
            "mean_gt_area_pct": round(float(np.mean(sub_areas) * 100.0), 4),
            "max_gt_area_pct": round(float(np.max(sub_areas) * 100.0), 4),
            "mean_latency_ms": round(float(np.mean(sub_lats)), 3),
            "auroc_vs_good": auroc_vs_good,
        }
    return breakdown


@torch.inference_mode()
def evaluate_patchcore_category(
    detector: PatchCoreDetector,
    category: str,
    dataset_root: str | Path | None = None,
    eval_batch_size: int = 8,
    warmup_runs: int = 5,
    val_ratio: float = 0.2,
    seed: int = 42,
    record_pixel_metrics: bool = True,
) -> dict[str, Any]:
    """Evaluate a frozen/reloaded `PatchCoreDetector` on the official MVTec AD test split.

    Computes all required image/pixel metrics strictly on `loaders["test"]` at native
    `original_size` resolution with single-image (`batch_size=1`) warmed-up timing:
    - Image AUROC & Pixel AUROC
    - Image Precision / Recall / F1 & Pixel Precision / Recall / F1
    - Per-defect-subtype breakdown (`good` + individual defect folders)
    - Inference time (ms/image mean & std) and peak CUDA VRAM (MB)
    """
    valid_cat = validate_mvtec_category(category)
    if detector.category != valid_cat:
        raise ValueError(
            f"Detector category '{detector.category}' does not match evaluation category '{valid_cat}'."
        )

    geom = detector.config.preprocessing.to_geometric_config()
    loaders = create_dataloaders(
        category=valid_cat,
        root=dataset_root,
        batch_size=eval_batch_size,
        eval_batch_size=eval_batch_size,
        val_ratio=val_ratio,
        seed=seed,
        geometric=geom,
        normalization=detector.config.preprocessing.normalization,
        include_original_mask=True,
        num_workers=0,
    )
    test_loader = loaders["test"]
    assert test_loader is not None

    first_batch = next(iter(test_loader))
    sample_x = first_batch["image"][:1].to(detector.device)
    first_orig_hw = (
        int(first_batch["original_size"][0, 0].item()),
        int(first_batch["original_size"][0, 1].item()),
    )
    for _ in range(max(0, warmup_runs)):
        _ = detector.scorer.score_batch(
            images=sample_x,
            target_size=first_orig_hw,
            smooth_at_size=detector.config.preprocessing.final_size,
            measure_memory=False,
        )
    if detector.device.type == "cuda":
        torch.cuda.synchronize(detector.device)
        torch.cuda.reset_peak_memory_stats(detector.device)

    image_labels: list[int] = []
    image_scores: list[float] = []
    image_preds: list[int] = []
    defect_types: list[str] = []
    gt_area_fractions: list[float] = []
    latencies_ms: list[float] = []

    pixel_targets: list[np.ndarray] = []
    pixel_scores: list[np.ndarray] = []

    for batch in test_loader:
        imgs = batch["image"]
        labels = batch["label"].tolist()
        orig_sizes = batch["original_size"]
        orig_masks = batch["original_mask"]
        batch_defects = batch["defect_type"]

        b = int(imgs.shape[0])
        for i in range(b):
            target_hw = (int(orig_sizes[i, 0].item()), int(orig_sizes[i, 1].item()))
            pred = detector.predict(imgs[i], original_size=target_hw)
            latencies_ms.append(float(pred.inference_time_ms))

            image_labels.append(int(labels[i]))
            image_scores.append(float(pred.anomaly_score))
            image_preds.append(1 if pred.status == "Anomaly" else 0)
            defect_types.append(str(batch_defects[i]))

            gt_raw = orig_masks[i].squeeze(0)
            gt_np = gt_raw.numpy() if isinstance(gt_raw, torch.Tensor) else np.asarray(gt_raw)
            gt_bin = (gt_np > 0.5).astype(np.uint8)
            gt_area_fractions.append(float(gt_bin.mean()))

            if record_pixel_metrics:
                pixel_targets.append(gt_bin.ravel())
                pixel_scores.append(np.ascontiguousarray(pred.anomaly_map, dtype=np.float32).ravel())

    if detector.device.type == "cuda":
        torch.cuda.synchronize(detector.device)
        peak_infer_vram_mb = float(torch.cuda.max_memory_allocated(detector.device) / (1024**2))
    else:
        peak_infer_vram_mb = 0.0

    y_img = np.asarray(image_labels, dtype=np.int32)
    s_img = np.asarray(image_scores, dtype=np.float64)
    p_img = np.asarray(image_preds, dtype=np.int32)

    if len(np.unique(y_img)) < 2:
        raise ValueError(
            f"Test split for category '{valid_cat}' must contain both normal and anomalous images."
        )

    image_auroc = float(roc_auc_score(y_img, s_img))
    img_prec, img_rec, img_f1, _ = precision_recall_fscore_support(
        y_img, p_img, average="binary", zero_division=0
    )

    pixel_auroc: float | None = None
    pix_prec: float | None = None
    pix_rec: float | None = None
    pix_f1: float | None = None
    if record_pixel_metrics:
        try:
            y_pix = np.concatenate(pixel_targets)
            s_pix = np.concatenate(pixel_scores)
            pixel_auroc = float(roc_auc_score(y_pix, s_pix))

            pix_thresh = detector.config.thresholds.pixel_threshold
            if pix_thresh is not None:
                if detector.config.thresholds.comparison_op == ">":
                    p_pix = (s_pix > pix_thresh).astype(np.uint8)
                else:
                    p_pix = (s_pix >= pix_thresh).astype(np.uint8)
                pp, pr, pf, _ = precision_recall_fscore_support(
                    y_pix, p_pix, average="binary", zero_division=0
                )
                pix_prec, pix_rec, pix_f1 = float(pp), float(pr), float(pf)
                del p_pix
            del y_pix, s_pix
        finally:
            pixel_targets.clear()
            pixel_scores.clear()
            gc.collect()

    per_defect = _compute_per_defect_breakdown(
        image_labels=image_labels,
        image_scores=image_scores,
        image_preds=image_preds,
        defect_types=defect_types,
        gt_area_fractions=gt_area_fractions,
        latencies_ms=latencies_ms,
    )

    return {
        "category": valid_cat,
        "test_samples": int(len(y_img)),
        "test_normal": int((y_img == 0).sum()),
        "test_anomalous": int((y_img == 1).sum()),
        "image_auroc": round(image_auroc, 6),
        "pixel_auroc": round(pixel_auroc, 6) if pixel_auroc is not None else None,
        "image_precision": round(float(img_prec), 6),
        "image_recall": round(float(img_rec), 6),
        "image_f1": round(float(img_f1), 6),
        "pixel_precision": round(pix_prec, 6) if pix_prec is not None else None,
        "pixel_recall": round(pix_rec, 6) if pix_rec is not None else None,
        "pixel_f1": round(pix_f1, 6) if pix_f1 is not None else None,
        "image_threshold": detector.config.thresholds.image_threshold,
        "pixel_threshold": detector.config.thresholds.pixel_threshold,
        "inference_time_ms": round(float(np.mean(latencies_ms)), 3),
        "inference_time_std_ms": round(float(np.std(latencies_ms)), 3),
        "peak_gpu_memory_mb": round(peak_infer_vram_mb, 2),
        "memory_bank_num_patches": int(detector.memory_bank.num_patches),
        "memory_bank_original_patches": int(detector.memory_bank.metadata.original_num_patches),
        "memory_bank_feature_dim": int(detector.memory_bank.feature_dim),
        "memory_bank_mb": round(float(detector.memory_bank.metadata.memory_mb), 4),
        "coreset_ratio": float(detector.coreset_config.coreset_ratio),
        "coreset_method": str(detector.coreset_config.method),
        "aggregation_mode": str(detector.feature_extractor.config.aggregation_mode),
        "scoring_method": str(detector.scorer.scoring_config.scoring_method),
        "device": str(detector.device),
        "batch_size_eval": 1,
        "per_defect_breakdown": per_defect,
    }


def compute_macro_average(per_category_metrics: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute unweighted Macro Average across evaluated MVTec AD categories."""
    keys = [
        "image_auroc",
        "pixel_auroc",
        "image_precision",
        "image_recall",
        "image_f1",
        "pixel_precision",
        "pixel_recall",
        "pixel_f1",
        "inference_time_ms",
        "peak_gpu_memory_mb",
        "memory_bank_mb",
        "memory_bank_pt_mb",
        "total_build_duration_s",
    ]
    macro: dict[str, Any] = {
        "aggregation": "macro_average",
        "num_categories": len(per_category_metrics),
    }
    for k in keys:
        vals = [
            float(m[k])
            for m in per_category_metrics
            if m.get(k) is not None and math.isfinite(float(m[k]))
        ]
        macro[k] = round(float(np.mean(vals)), 6) if vals else None
    return macro


def _select_representative_indices(ds_test: MVTecDataset) -> list[tuple[int, str, float, int]]:
    """Select up to 4 test images: normal, small defect, large defect, multi-region/distinct defect."""
    normal_idx = next(i for i, r in enumerate(ds_test.samples) if r.label == 0)
    anom_stats: list[tuple[int, str, float, int]] = []

    for i, rec in enumerate(ds_test.samples):
        if rec.label != 1:
            continue
        if rec.mask_path is not None:
            with Image.open(rec.mask_path) as m_raw:
                mask_bin = np.asarray(m_raw.convert("L"), dtype=np.uint8) > 127
        else:
            mask_bin = np.zeros((1, 1), dtype=bool)
        area_frac = float(mask_bin.mean())
        _, num_regions = ndimage.label(mask_bin)
        anom_stats.append((i, str(rec.defect_type), area_frac, int(num_regions)))

    selected: list[tuple[int, str, float, int]] = [(normal_idx, "normal", 0.0, 0)]
    used_indices = {normal_idx}
    used_defects: set[str] = set()

    if not anom_stats:
        return selected

    nonzero = [x for x in anom_stats if x[2] > 0.0] or anom_stats
    smallest = min(nonzero, key=lambda x: x[2])
    selected.append((smallest[0], "small_defect", smallest[2], smallest[3]))
    used_indices.add(smallest[0])
    used_defects.add(smallest[1])

    remaining = [x for x in nonzero if x[0] not in used_indices]
    if remaining:
        largest = max(remaining, key=lambda x: x[2])
        selected.append((largest[0], "large_defect", largest[2], largest[3]))
        used_indices.add(largest[0])
        used_defects.add(largest[1])

    remaining = [x for x in nonzero if x[0] not in used_indices]
    if remaining:
        multi_distinct = [
            x for x in remaining if x[3] >= 2 and x[1] not in used_defects
        ] or [x for x in remaining if x[3] >= 2] or [
            x for x in remaining if x[1] not in used_defects
        ] or remaining
        # Pick median-area candidate from preferred pool
        multi_distinct_sorted = sorted(multi_distinct, key=lambda x: x[2])
        fourth = multi_distinct_sorted[len(multi_distinct_sorted) // 2]
        role = "multi_region_defect" if fourth[3] >= 2 else "distinct_defect"
        selected.append((fourth[0], role, fourth[2], fourth[3]))

    return selected


def save_representative_samples(
    detector: PatchCoreDetector,
    category: str,
    dataset_root: str | Path,
    out_path: str | Path,
) -> dict[str, Any]:
    """Run reloaded PatchCore detector on Normal, Small, Large & Multi-Region test samples."""
    valid_cat = validate_mvtec_category(category)
    out_file = Path(out_path)
    geom = detector.config.preprocessing.to_geometric_config()
    ds_test = MVTecDataset(
        category=valid_cat,
        split="test",
        root=dataset_root,
        geometric=geom,
        normalization=detector.config.preprocessing.normalization,
        include_original_mask=True,
    )

    chosen = _select_representative_indices(ds_test)
    fig, axes = plt.subplots(len(chosen), 4, figsize=(15.5, 3.6 * len(chosen)))
    if len(chosen) == 1:
        axes = np.expand_dims(axes, axis=0)

    sample_logs: list[dict[str, Any]] = []
    cached: list[tuple[dict[str, Any], Any, str, float, int]] = []
    vmax_candidates: list[float] = []

    for idx, role, area_frac, num_regions in chosen:
        sample = ds_test[idx]
        orig_hw = (
            int(sample["original_size"][0].item()),
            int(sample["original_size"][1].item()),
        )
        pred = detector.predict(sample["image_path"], original_size=orig_hw)
        cached.append((sample, pred, role, area_frac, num_regions))
        vmax_candidates.append(float(np.percentile(pred.anomaly_map, 99.8)))

    vmax = max(vmax_candidates + [1e-4])

    for row_idx, (sample, pred, role, area_frac, num_regions) in enumerate(cached):
        with Image.open(sample["image_path"]) as raw:
            orig_rgb = np.asarray(raw.convert("RGB"), dtype=np.float32) / 255.0
        gt_mask = sample["original_mask"].squeeze(0).numpy()
        amap = pred.anomaly_map

        norm_map = np.clip(amap / vmax, 0.0, 1.0)
        heat = plt.cm.jet(norm_map)[..., :3]
        overlay = np.clip(0.55 * orig_rgb + 0.45 * heat, 0.0, 1.0)

        area_str = (
            f"area={area_frac * 100.0:.2f}%, reg={num_regions}"
            if sample["label"] == 1
            else "clean good"
        )
        panels = [
            (
                orig_rgb,
                f"{valid_cat} [{role}]\n{sample['defect_type']} ({area_str})",
                None,
            ),
            (
                gt_mask,
                f"Ground Truth Mask\n{gt_mask.shape[0]}x{gt_mask.shape[1]}",
                "gray",
            ),
            (
                amap,
                f"Anomaly Map (Pred={pred.status})\n"
                f"score={pred.anomaly_score:.4f} | {pred.inference_time_ms:.1f}ms",
                "jet",
            ),
            (
                overlay,
                (
                    f"Prediction Overlay\nimg_thresh={pred.image_threshold:.4f}"
                    if pred.image_threshold is not None
                    else "Prediction Overlay"
                ),
                None,
            ),
        ]
        for col_idx, (img_data, title, cmap) in enumerate(panels):
            ax = axes[row_idx, col_idx]
            if cmap == "jet":
                ax.imshow(img_data, cmap="jet", vmin=0.0, vmax=vmax)
            elif cmap == "gray":
                ax.imshow(img_data, cmap="gray", vmin=0.0, vmax=1.0)
            else:
                ax.imshow(img_data)
            ax.set_title(title, fontsize=9)
            ax.axis("off")

        sample_logs.append(
            {
                "role": role,
                "image_path": Path(sample["image_path"]).name,
                "true_label": int(sample["label"]),
                "defect_type": str(sample["defect_type"]),
                "defect_area_pct": round(area_frac * 100.0, 4),
                "num_defect_regions": int(num_regions),
                **pred.to_summary_dict(),
            }
        )

    out_file.parent.mkdir(parents=True, exist_ok=True)
    plt.suptitle(
        f"PatchCore Reloaded Inference Samples — {valid_cat}",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(out_file, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return {
        "category": valid_cat,
        "figure_path": str(out_file),
        "samples": sample_logs,
    }


@torch.no_grad()
def _extract_category_train_embeddings(
    category: str,
    cfg: PatchCoreConfig,
    dataset_root: Path,
    extractor: PatchCoreFeatureExtractor,
    target_device: torch.device,
) -> tuple[torch.Tensor, int, tuple[int, int] | None, float, float]:
    """Extract `train/good` patch embeddings once onto CPU for controlled coreset ablations."""
    loaders = create_dataloaders(
        category=category,
        root=dataset_root,
        batch_size=cfg.batch_size,
        eval_batch_size=cfg.eval_batch_size,
        val_ratio=cfg.val_ratio,
        seed=cfg.seed,
        image_size=cfg.image_size,
        center_crop=cfg.center_crop,
        normalization=cfg.normalization,
        include_original_mask=False,
        num_workers=cfg.num_workers,
        pin_memory=(target_device.type == "cuda"),
        shuffle_train=False,
    )
    train_loader = loaders["train"]
    assert train_loader is not None

    if target_device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(target_device)
        torch.cuda.synchronize(target_device)

    t0 = time.perf_counter()
    builder = PatchCoreMemoryBankBuilder(
        category=category,
        feature_extractor=extractor,
        coreset_config=cfg.coreset_config,
        device=target_device,
    )
    builder.add_dataloader(train_loader)
    if target_device.type == "cuda":
        torch.cuda.synchronize(target_device)
        extract_vram_mb = float(torch.cuda.max_memory_allocated(target_device) / (1024**2))
    else:
        extract_vram_mb = 0.0
    extract_duration_s = time.perf_counter() - t0

    raw_embeddings = torch.cat(builder._cpu_chunks, dim=0).contiguous()
    num_imgs = builder._num_images
    spatial_shape = builder._spatial_shape
    builder.reset()
    return raw_embeddings, num_imgs, spatial_shape, extract_duration_s, extract_vram_mb


def run_controlled_ablations(
    dataset_root: str | Path,
    categories: tuple[str, ...] | list[str] = (
        "bottle",
        "carpet",
        "metal_nut",
        "toothbrush",
        "screw",
    ),
    coreset_ratios: tuple[float, ...] = (0.01, 0.05, 0.10, 0.25),
    base_cfg: PatchCoreConfig | None = None,
    artifacts_root: str | Path | None = None,
    device: str | torch.device | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run controlled in-memory real-MVTec ablations without saving extra .pt artifacts.

    Experiments covered:
    1. Coreset ratio ablation (`0.01`, `0.05`, `0.10` baseline, `0.25`) using `approx_greedy`
       and `projection_dim=128` on the exact same `train/good` patch embeddings.
    2. Scoring method comparison (`reweighted_max_patch_distance` Eq. 7 vs raw
       `max_patch_distance`) at `coreset_ratio=0.10`, recalibrating thresholds on `val`.
    3. Feature aggregation comparison (`aggregation_mode="patchcore"` two-stage vs
       `"avgpool_single_stage"`) at `coreset_ratio=0.10`.
    """
    cfg = base_cfg if base_cfg is not None else PatchCoreConfig()
    cats = resolve_categories(list(categories))
    root_path = Path(dataset_root)
    art_root = Path(artifacts_root) if artifacts_root is not None else None
    target_device = torch.device(
        device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    patchcore_extractor = PatchCoreFeatureExtractor(config=cfg.feature_config).to(target_device)
    patchcore_extractor.eval()

    avgpool_feature_cfg = replace(
        cfg.feature_config,
        aggregation_mode="avgpool_single_stage",
    )
    avgpool_cfg = replace(cfg, feature_config=avgpool_feature_cfg)
    avgpool_extractor = PatchCoreFeatureExtractor(config=avgpool_feature_cfg).to(target_device)
    avgpool_extractor.eval()

    records: list[dict[str, Any]] = []

    for cat in cats:
        if verbose:
            print(f"\n--- Ablations [{cat}] (in-memory on real MVTec AD) ---", flush=True)

        loaders = create_dataloaders(
            category=cat,
            root=root_path,
            batch_size=cfg.batch_size,
            eval_batch_size=cfg.eval_batch_size,
            val_ratio=cfg.val_ratio,
            seed=cfg.seed,
            image_size=cfg.image_size,
            center_crop=cfg.center_crop,
            normalization=cfg.normalization,
            include_original_mask=False,
            num_workers=cfg.num_workers,
            pin_memory=(target_device.type == "cuda"),
            shuffle_train=False,
        )
        val_loader = loaders["val"]
        assert val_loader is not None

        raw_emb, n_train, spatial_hw, ext_s, ext_vram_mb = _extract_category_train_embeddings(
            category=cat,
            cfg=cfg,
            dataset_root=root_path,
            extractor=patchcore_extractor,
            target_device=target_device,
        )

        baseline_detector: PatchCoreDetector | None = None

        # 1. Coreset ratios
        for ratio in coreset_ratios:
            exp_name = f"coreset_ratio_{ratio:.2f}"
            is_baseline_010 = (
                abs(ratio - cfg.coreset_config.coreset_ratio) < 1e-9
                and art_root is not None
                and (art_root / cat / "memory_bank.pt").is_file()
            )
            variant_coreset = replace(
                cfg.coreset_config,
                coreset_ratio=ratio,
            )
            variant_cfg = replace(cfg, coreset_config=variant_coreset)

            if is_baseline_010 and art_root is not None:
                det = PatchCoreDetector.load(art_root / cat, device=target_device)
                build_extract_s = float(det.config.hyperparameters.get("extract_duration_s", ext_s))
                build_sel_s = float(det.memory_bank.metadata.selection_duration_s)
                build_cal_s = float(det.config.hyperparameters.get("calibration_duration_s", 0.0))
                build_vram = float(det.config.hyperparameters.get("peak_gpu_memory_mb", ext_vram_mb))
            else:
                if target_device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(target_device)
                bank = PatchCoreMemoryBank.from_embeddings(
                    category=cat,
                    embeddings=raw_emb,
                    coreset_config=variant_coreset,
                    num_train_images=n_train,
                    spatial_shape=spatial_hw,
                )
                det = PatchCoreDetector.from_config(
                    category=cat,
                    memory_bank=bank,
                    feature_extractor=patchcore_extractor,
                    patchcore_config=variant_cfg,
                    thresholds=None,
                    device=target_device,
                )
                cal_t0 = time.perf_counter()
                calibrate_thresholds_on_val(
                    detector=det,
                    val_loader=val_loader,
                    target_fpr=variant_cfg.target_fpr,
                    pixel_target_fpr=variant_cfg.pixel_target_fpr,
                    quantile_method=variant_cfg.quantile_method,
                    comparison_op=variant_cfg.comparison_op,
                )
                build_cal_s = time.perf_counter() - cal_t0
                build_extract_s = ext_s
                build_sel_s = bank.metadata.selection_duration_s
                build_vram = max(
                    ext_vram_mb,
                    float(bank.metadata.peak_gpu_memory_mb),
                    float(torch.cuda.max_memory_allocated(target_device) / (1024**2))
                    if target_device.type == "cuda"
                    else 0.0,
                )

            ev = evaluate_patchcore_category(
                detector=det,
                category=cat,
                dataset_root=root_path,
                eval_batch_size=cfg.eval_batch_size,
                warmup_runs=3,
            )
            rec = {
                "experiment_group": "coreset_ratio",
                "experiment_name": exp_name,
                "category": cat,
                "coreset_ratio": float(ratio),
                "aggregation_mode": "patchcore",
                "scoring_method": cfg.scoring_config.scoring_method,
                "original_num_patches": ev["memory_bank_original_patches"],
                "selected_num_patches": ev["memory_bank_num_patches"],
                "memory_bank_mb": ev["memory_bank_mb"],
                "extract_duration_s": round(build_extract_s, 3),
                "selection_duration_s": round(build_sel_s, 3),
                "calibration_duration_s": round(build_cal_s, 3),
                "peak_build_vram_mb": round(build_vram, 2),
                "image_auroc": ev["image_auroc"],
                "pixel_auroc": ev["pixel_auroc"],
                "image_f1": ev["image_f1"],
                "pixel_f1": ev["pixel_f1"],
                "inference_time_ms": ev["inference_time_ms"],
                "peak_infer_vram_mb": ev["peak_gpu_memory_mb"],
            }
            records.append(rec)
            if verbose:
                print(
                    f"  [{cat}] {exp_name}: ImgAUROC={rec['image_auroc']:.4f} | "
                    f"PixAUROC={rec['pixel_auroc']:.4f} | Bank={rec['memory_bank_mb']:.2f}MB | "
                    f"Sel={rec['selection_duration_s']:.2f}s | Lat={rec['inference_time_ms']:.1f}ms",
                    flush=True,
                )

            if abs(ratio - cfg.coreset_config.coreset_ratio) < 1e-9:
                baseline_detector = det
            else:
                del det
                gc.collect()
                if target_device.type == "cuda":
                    torch.cuda.empty_cache()

        # Free raw category embeddings before next stage
        del raw_emb
        gc.collect()

        # 2. Scoring method ablation (max_patch_distance without Eq.7 reweighting)
        if baseline_detector is not None:
            raw_score_cfg = replace(
                cfg.scoring_config,
                scoring_method="max_patch_distance",
            )
            raw_patchcore_cfg = replace(cfg, scoring_config=raw_score_cfg)
            raw_score_det = PatchCoreDetector.from_config(
                category=cat,
                memory_bank=baseline_detector.memory_bank,
                feature_extractor=patchcore_extractor,
                patchcore_config=raw_patchcore_cfg,
                thresholds=None,
                device=target_device,
            )
            cal_t0 = time.perf_counter()
            calibrate_thresholds_on_val(
                detector=raw_score_det,
                val_loader=val_loader,
                target_fpr=raw_patchcore_cfg.target_fpr,
                pixel_target_fpr=raw_patchcore_cfg.pixel_target_fpr,
                quantile_method=raw_patchcore_cfg.quantile_method,
                comparison_op=raw_patchcore_cfg.comparison_op,
            )
            raw_cal_s = time.perf_counter() - cal_t0
            ev_raw = evaluate_patchcore_category(
                detector=raw_score_det,
                category=cat,
                dataset_root=root_path,
                eval_batch_size=cfg.eval_batch_size,
                warmup_runs=3,
            )
            rec_raw = {
                "experiment_group": "scoring_method",
                "experiment_name": "scoring_max_patch_distance",
                "category": cat,
                "coreset_ratio": float(cfg.coreset_config.coreset_ratio),
                "aggregation_mode": "patchcore",
                "scoring_method": "max_patch_distance",
                "original_num_patches": ev_raw["memory_bank_original_patches"],
                "selected_num_patches": ev_raw["memory_bank_num_patches"],
                "memory_bank_mb": ev_raw["memory_bank_mb"],
                "extract_duration_s": round(ext_s, 3),
                "selection_duration_s": round(
                    float(baseline_detector.memory_bank.metadata.selection_duration_s), 3
                ),
                "calibration_duration_s": round(raw_cal_s, 3),
                "peak_build_vram_mb": round(ext_vram_mb, 2),
                "image_auroc": ev_raw["image_auroc"],
                "pixel_auroc": ev_raw["pixel_auroc"],
                "image_f1": ev_raw["image_f1"],
                "pixel_f1": ev_raw["pixel_f1"],
                "inference_time_ms": ev_raw["inference_time_ms"],
                "peak_infer_vram_mb": ev_raw["peak_gpu_memory_mb"],
            }
            records.append(rec_raw)
            if verbose:
                print(
                    f"  [{cat}] scoring_max_patch_distance: ImgAUROC={rec_raw['image_auroc']:.4f} | "
                    f"PixAUROC={rec_raw['pixel_auroc']:.4f} | Lat={rec_raw['inference_time_ms']:.1f}ms",
                    flush=True,
                )
            del raw_score_det, baseline_detector
            gc.collect()
            if target_device.type == "cuda":
                torch.cuda.empty_cache()

        # 3. Feature aggregation ablation (avgpool_single_stage vs patchcore baseline)
        avg_det, avg_sum = train_patchcore_category(
            category=cat,
            cfg=avgpool_cfg,
            dataset_root=root_path,
            artifact_dir=None,
            device=target_device,
            feature_extractor=avgpool_extractor,
            verbose=False,
        )
        ev_avg = evaluate_patchcore_category(
            detector=avg_det,
            category=cat,
            dataset_root=root_path,
            eval_batch_size=cfg.eval_batch_size,
            warmup_runs=3,
        )
        rec_avg = {
            "experiment_group": "aggregation_mode",
            "experiment_name": "aggregation_avgpool_single_stage",
            "category": cat,
            "coreset_ratio": float(cfg.coreset_config.coreset_ratio),
            "aggregation_mode": "avgpool_single_stage",
            "scoring_method": cfg.scoring_config.scoring_method,
            "original_num_patches": ev_avg["memory_bank_original_patches"],
            "selected_num_patches": ev_avg["memory_bank_num_patches"],
            "memory_bank_mb": ev_avg["memory_bank_mb"],
            "extract_duration_s": avg_sum["extract_duration_s"],
            "selection_duration_s": avg_sum["selection_duration_s"],
            "calibration_duration_s": avg_sum["calibration_duration_s"],
            "peak_build_vram_mb": avg_sum["peak_gpu_memory_mb"],
            "image_auroc": ev_avg["image_auroc"],
            "pixel_auroc": ev_avg["pixel_auroc"],
            "image_f1": ev_avg["image_f1"],
            "pixel_f1": ev_avg["pixel_f1"],
            "inference_time_ms": ev_avg["inference_time_ms"],
            "peak_infer_vram_mb": ev_avg["peak_gpu_memory_mb"],
        }
        records.append(rec_avg)
        if verbose:
            print(
                f"  [{cat}] aggregation_avgpool_single_stage: ImgAUROC={rec_avg['image_auroc']:.4f} | "
                f"PixAUROC={rec_avg['pixel_auroc']:.4f} | Lat={rec_avg['inference_time_ms']:.1f}ms",
                flush=True,
            )
        del avg_det
        gc.collect()
        if target_device.type == "cuda":
            torch.cuda.empty_cache()

    # Aggregate macro summary per experiment_name
    exp_names: list[str] = []
    for rec in records:
        if rec["experiment_name"] not in exp_names:
            exp_names.append(rec["experiment_name"])

    by_experiment_macro: list[dict[str, Any]] = []
    agg_keys = (
        "image_auroc",
        "pixel_auroc",
        "image_f1",
        "pixel_f1",
        "inference_time_ms",
        "memory_bank_mb",
        "selected_num_patches",
        "extract_duration_s",
        "selection_duration_s",
        "calibration_duration_s",
    )
    for name in exp_names:
        sub = [r for r in records if r["experiment_name"] == name]
        summary_row: dict[str, Any] = {
            "experiment_group": sub[0]["experiment_group"],
            "experiment_name": name,
            "coreset_ratio": sub[0]["coreset_ratio"],
            "aggregation_mode": sub[0]["aggregation_mode"],
            "scoring_method": sub[0]["scoring_method"],
            "num_categories": len(sub),
        }
        for k in agg_keys:
            vals = [float(r[k]) for r in sub if r.get(k) is not None]
            summary_row[k] = round(float(np.mean(vals)), 4 if "mb" in k or "s" in k else 6) if vals else None
        by_experiment_macro.append(summary_row)

    return {
        "categories": cats,
        "device": str(target_device),
        "by_experiment_macro": by_experiment_macro,
        "runs": records,
    }


__all__ = [
    "MVTEC_CATEGORIES",
    "compute_macro_average",
    "evaluate_patchcore_category",
    "run_controlled_ablations",
    "save_representative_samples",
]
