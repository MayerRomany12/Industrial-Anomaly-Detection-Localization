r"""CLI to train, calibrate on val, reload-verify, evaluate on test, and ablate PatchCore on MVTec AD.

Examples:
    # Phase 6A: normal-only training + val calibration + reload check (zero test access)
    python scripts/train_patchcore.py --stage train --categories all --dataset-root E:\AI_FINALphase\mvtec_anomaly_detection

    # Phase 6B: reload saved artifacts and run full 15-category official test evaluation + samples
    python scripts/train_patchcore.py --stage evaluate --categories all --dataset-root E:\AI_FINALphase\mvtec_anomaly_detection

    # Full test evaluation + controlled real-MVTec ablations (coreset ratios, scoring, aggregation)
    python scripts/train_patchcore.py --stage evaluate --categories all --run-ablations --dataset-root E:\AI_FINALphase\mvtec_anomaly_detection
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data import MVTEC_CATEGORIES, resolve_categories, resolve_dataset_root
from src.models.patchcore import (
    DEFAULT_ARTIFACTS_ROOT,
    CoresetConfig,
    PatchCoreConfig,
    PatchCoreDetector,
    PatchCoreFeatureExtractor,
    PatchFeatureConfig,
    ScoringConfig,
    compute_macro_average,
    evaluate_patchcore_category,
    run_controlled_ablations,
    save_representative_samples,
    train_patchcore_category,
)


def _artifact_disk_mb(artifact_dir: Path) -> float:
    total_bytes = sum(p.stat().st_size for p in artifact_dir.rglob("*") if p.is_file())
    return round(total_bytes / (1024**2), 4)


def _memory_bank_pt_mb(artifact_dir: Path) -> float:
    pt_file = artifact_dir / "memory_bank.pt"
    return round(pt_file.stat().st_size / (1024**2), 4) if pt_file.is_file() else 0.0


def write_phase6a_summary(
    results_dir: Path,
    records: list[dict[str, Any]],
    cfg: PatchCoreConfig,
) -> None:
    """Persist Phase 6A normal-only build/calibration summary (JSON + CSV)."""
    results_dir.mkdir(parents=True, exist_ok=True)
    order = {c: i for i, c in enumerate(MVTEC_CATEGORIES)}
    ordered = sorted(records, key=lambda r: order.get(r["category"], 999))

    totals = {
        "num_categories": len(ordered),
        "total_train_images": int(sum(int(r.get("num_train_images", 0)) for r in ordered)),
        "total_val_images": int(sum(int(r.get("num_val_images", 0)) for r in ordered)),
        "total_original_patches": int(sum(int(r.get("original_num_patches", 0)) for r in ordered)),
        "total_selected_patches": int(sum(int(r.get("selected_num_patches", 0)) for r in ordered)),
        "total_memory_mb": round(float(sum(float(r.get("memory_mb", 0.0)) for r in ordered)), 4),
        "total_disk_mb": round(float(sum(float(r.get("disk_size_mb", 0.0)) for r in ordered)), 4),
        "total_build_duration_s": round(
            float(sum(float(r.get("total_build_duration_s", 0.0)) for r in ordered)), 2
        ),
        "max_peak_gpu_memory_mb": round(
            float(max([float(r.get("peak_gpu_memory_mb", 0.0)) for r in ordered] + [0.0])), 2
        ),
        "mean_val_latency_ms": round(
            float(np.mean([float(r["val_mean_latency_ms"]) for r in ordered if r.get("val_mean_latency_ms") is not None]))
            if any(r.get("val_mean_latency_ms") is not None for r in ordered)
            else 0.0,
            3,
        ),
    }
    payload = {
        "model": "patchcore",
        "stage": "phase6a_train_val_only",
        "config": cfg.to_dict(),
        "totals": totals,
        "categories": ordered,
    }
    (results_dir / "phase6a_train_val_summary.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )

    csv_fields = [
        "category",
        "num_train_images",
        "num_val_images",
        "original_num_patches",
        "selected_num_patches",
        "feature_dim",
        "coreset_ratio",
        "memory_mb",
        "disk_size_mb",
        "extract_duration_s",
        "selection_duration_s",
        "calibration_duration_s",
        "total_build_duration_s",
        "peak_gpu_memory_mb",
        "image_threshold",
        "pixel_threshold",
        "val_mean_latency_ms",
        "reload_verified",
    ]
    with (results_dir / "phase6a_train_val_summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields, extrasaction="ignore")
        writer.writeheader()
        for rec in ordered:
            writer.writerow(rec)


def write_results_summary(
    results_dir: Path,
    records: list[dict[str, Any]],
    cfg_dict: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Persist Phase 6B per-category + Macro Average official test metrics as JSON and CSV."""
    results_dir.mkdir(parents=True, exist_ok=True)
    order = {c: i for i, c in enumerate(MVTEC_CATEGORIES)}
    ordered = sorted(records, key=lambda r: order.get(r["category"], 999))
    macro = compute_macro_average(ordered)

    payload: dict[str, Any] = {
        "model": "patchcore",
        "stage": "phase6b_official_test_evaluation",
        "macro_average": macro,
        "categories": ordered,
    }
    if cfg_dict is not None:
        payload["config"] = cfg_dict

    (results_dir / "metrics_summary.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )

    csv_fields = [
        "category",
        "test_samples",
        "test_normal",
        "test_anomalous",
        "image_auroc",
        "pixel_auroc",
        "image_f1",
        "image_precision",
        "image_recall",
        "pixel_f1",
        "pixel_precision",
        "pixel_recall",
        "inference_time_ms",
        "inference_time_std_ms",
        "memory_bank_num_patches",
        "memory_bank_original_patches",
        "memory_bank_mb",
        "memory_bank_pt_mb",
        "peak_gpu_memory_mb",
        "total_build_duration_s",
        "image_threshold",
        "pixel_threshold",
    ]
    with (results_dir / "metrics_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields, extrasaction="ignore")
        writer.writeheader()
        for rec in ordered:
            writer.writerow(rec)
        writer.writerow({"category": "MACRO_AVERAGE", **macro})
    return payload


def write_ablation_summary(results_dir: Path, ablation_data: dict[str, Any]) -> None:
    """Persist controlled real-MVTec ablation results (JSON + CSV)."""
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "ablation_summary.json").write_text(
        json.dumps(ablation_data, indent=2) + "\n", encoding="utf-8"
    )

    csv_fields = [
        "row_type",
        "experiment_group",
        "experiment_name",
        "category",
        "coreset_ratio",
        "aggregation_mode",
        "scoring_method",
        "original_num_patches",
        "selected_num_patches",
        "memory_bank_mb",
        "extract_duration_s",
        "selection_duration_s",
        "calibration_duration_s",
        "peak_build_vram_mb",
        "image_auroc",
        "pixel_auroc",
        "image_f1",
        "pixel_f1",
        "inference_time_ms",
        "peak_infer_vram_mb",
    ]
    with (results_dir / "ablation_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields, extrasaction="ignore")
        writer.writeheader()
        for run in ablation_data.get("runs", []):
            writer.writerow({"row_type": "per_category", **run})
        for agg in ablation_data.get("by_experiment_macro", []):
            writer.writerow({"row_type": "macro_average", "category": "MACRO_AVERAGE", **agg})


def _load_phase6a_map(results_dir: Path) -> dict[str, dict[str, Any]]:
    p = results_dir / "phase6a_train_val_summary.json"
    if not p.is_file():
        return {}
    raw = json.loads(p.read_text(encoding="utf-8"))
    return {r["category"]: r for r in raw.get("categories", []) if "category" in r}


def _run_train_stage(
    categories: list[str],
    cfg: PatchCoreConfig,
    dataset_root: Path,
    artifacts_root: Path,
    results_dir: Path,
    device: str | None,
    skip_existing: bool,
) -> None:
    existing_by_cat = _load_phase6a_map(results_dir)
    shared_extractor = PatchCoreFeatureExtractor(config=cfg.feature_config)

    for cat in categories:
        cat_dir = artifacts_root / cat
        ckpt_exists = (cat_dir / "memory_bank.pt").is_file() and (cat_dir / "config.json").is_file()
        if skip_existing and ckpt_exists and cat in existing_by_cat:
            print(f"\n=== [{cat}] Skipping Phase 6A (already trained & verified) ===", flush=True)
            continue

        print(f"\n==================== [{cat}] Training PatchCore (train/good + val) ====================", flush=True)
        detector, train_summary = train_patchcore_category(
            category=cat,
            cfg=cfg,
            dataset_root=dataset_root,
            artifact_dir=cat_dir,
            device=device,
            feature_extractor=shared_extractor,
            verbose=True,
        )
        reloaded = PatchCoreDetector.load(cat_dir, device=device)

        rec = {
            **train_summary,
            "artifact_dir": str(cat_dir),
            "disk_size_mb": _artifact_disk_mb(cat_dir),
            "reload_verified": bool(
                reloaded.category == cat
                and reloaded.memory_bank.shape == detector.memory_bank.shape
            ),
        }
        existing_by_cat[cat] = rec
        write_phase6a_summary(results_dir, list(existing_by_cat.values()), cfg)

        del detector, reloaded
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _run_evaluate_stage(
    categories: list[str],
    cfg: PatchCoreConfig,
    dataset_root: Path,
    artifacts_root: Path,
    results_dir: Path,
    device: str | None,
    eval_batch_size: int,
    warmup_runs: int,
    skip_existing: bool,
) -> dict[str, Any]:
    phase6a_by_cat = _load_phase6a_map(results_dir)

    summary_file = results_dir / "metrics_summary.json"
    existing_eval: dict[str, dict[str, Any]] = {}
    if summary_file.is_file():
        old = json.loads(summary_file.read_text(encoding="utf-8"))
        for rec in old.get("categories", []):
            existing_eval[rec["category"]] = rec

    for cat in categories:
        cat_dir = artifacts_root / cat
        sample_png = results_dir / "samples" / f"{cat}_samples.png"
        if skip_existing and cat in existing_eval and sample_png.is_file():
            print(f"\n=== [{cat}] Skipping Phase 6B (already evaluated) ===", flush=True)
            continue

        print(f"\n==================== [{cat}] Evaluating Reloaded PatchCore (test) ====================", flush=True)
        reloaded = PatchCoreDetector.load(cat_dir, device=device)
        ev = evaluate_patchcore_category(
            detector=reloaded,
            category=cat,
            dataset_root=dataset_root,
            eval_batch_size=eval_batch_size,
            warmup_runs=warmup_runs,
            val_ratio=cfg.val_ratio,
            seed=cfg.seed,
            record_pixel_metrics=True,
        )
        sample_info = save_representative_samples(
            detector=reloaded,
            category=cat,
            dataset_root=dataset_root,
            out_path=sample_png,
        )

        p6a = phase6a_by_cat.get(cat, {})
        hps = reloaded.config.hyperparameters
        merged = {
            **ev,
            "num_train_images": int(
                p6a.get("num_train_images", reloaded.memory_bank.metadata.num_train_images)
            ),
            "num_val_images": int(p6a.get("num_val_images", hps.get("num_val_images", 0))),
            "memory_bank_pt_mb": _memory_bank_pt_mb(cat_dir),
            "artifact_disk_mb": _artifact_disk_mb(cat_dir),
            "extract_duration_s": p6a.get("extract_duration_s", hps.get("extract_duration_s")),
            "selection_duration_s": p6a.get(
                "selection_duration_s", round(reloaded.memory_bank.metadata.selection_duration_s, 4)
            ),
            "calibration_duration_s": p6a.get(
                "calibration_duration_s", hps.get("calibration_duration_s")
            ),
            "total_build_duration_s": p6a.get(
                "total_build_duration_s", hps.get("total_build_duration_s")
            ),
            "build_peak_gpu_memory_mb": p6a.get(
                "peak_gpu_memory_mb", hps.get("peak_gpu_memory_mb")
            ),
            "sample_figure": str(sample_png),
            "sample_predictions": sample_info["samples"],
        }
        existing_eval[cat] = merged
        payload = write_results_summary(results_dir, list(existing_eval.values()), cfg.to_dict())

        print(
            f"[{cat}] TEST RESULTS (Reloaded): "
            f"ImgAUROC={ev['image_auroc']:.4f} | PixAUROC={ev['pixel_auroc']:.4f} | "
            f"ImgF1={ev['image_f1']:.4f} | PixF1={ev['pixel_f1']:.4f} | "
            f"Latency={ev['inference_time_ms']:.2f}ms | Bank={ev['memory_bank_mb']:.2f}MB | "
            f"InferVRAM={ev['peak_gpu_memory_mb']:.1f}MB",
            flush=True,
        )

        del reloaded
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if existing_eval:
        payload = write_results_summary(results_dir, list(existing_eval.values()), cfg.to_dict())
    else:
        payload = {"model": "patchcore", "macro_average": {}, "categories": []}

    print("\n==================== MACRO AVERAGE SUMMARY ====================", flush=True)
    print(json.dumps(payload["macro_average"], indent=2), flush=True)
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Train, calibrate, evaluate, and ablate PatchCore on MVTec AD."
    )
    parser.add_argument("--categories", nargs="+", default=["all"])
    parser.add_argument("--dataset-root", type=Path, default=None)
    parser.add_argument("--artifacts-root", type=Path, default=DEFAULT_ARTIFACTS_ROOT)
    parser.add_argument("--results-dir", type=Path, default=Path("results") / "patchcore")
    parser.add_argument("--stage", choices=("train", "evaluate", "all"), default="evaluate")
    parser.add_argument("--coreset-ratio", type=float, default=0.10)
    parser.add_argument("--projection-dim", type=int, default=128)
    parser.add_argument("--coreset-chunk-size", type=int, default=65536)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--warmup-runs", type=int, default=5)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--aggregation-mode",
        choices=("patchcore", "avgpool_single_stage"),
        default="patchcore",
    )
    parser.add_argument(
        "--scoring-method",
        choices=("reweighted_max_patch_distance", "max_patch_distance"),
        default="reweighted_max_patch_distance",
    )
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--run-ablations", action="store_true")
    parser.add_argument(
        "--ablation-categories",
        nargs="+",
        default=["bottle", "carpet", "metal_nut", "toothbrush", "screw"],
    )
    parser.add_argument(
        "--ablation-ratios",
        nargs="+",
        type=float,
        default=[0.01, 0.05, 0.10, 0.25],
    )
    args = parser.parse_args(argv)

    categories = (
        resolve_categories("all")
        if len(args.categories) == 1 and args.categories[0] == "all"
        else resolve_categories(args.categories)
    )
    dataset_root = resolve_dataset_root(args.dataset_root)

    cfg = PatchCoreConfig(
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        val_ratio=args.val_ratio,
        seed=args.seed,
        feature_config=PatchFeatureConfig(aggregation_mode=args.aggregation_mode),
        coreset_config=CoresetConfig(
            coreset_ratio=args.coreset_ratio,
            projection_dim=args.projection_dim,
            seed=args.seed,
            selection_device=args.device,
            chunk_size=args.coreset_chunk_size,
        ),
        scoring_config=ScoringConfig(scoring_method=args.scoring_method),
    )

    if args.stage in ("train", "all"):
        _run_train_stage(
            categories=categories,
            cfg=cfg,
            dataset_root=dataset_root,
            artifacts_root=args.artifacts_root,
            results_dir=args.results_dir,
            device=args.device,
            skip_existing=args.skip_existing,
        )

    if args.stage in ("evaluate", "all"):
        _run_evaluate_stage(
            categories=categories,
            cfg=cfg,
            dataset_root=dataset_root,
            artifacts_root=args.artifacts_root,
            results_dir=args.results_dir,
            device=args.device,
            eval_batch_size=args.eval_batch_size,
            warmup_runs=args.warmup_runs,
            skip_existing=args.skip_existing,
        )

    if args.run_ablations:
        print("\n==================== CONTROLLED REAL-MVTEC ABLATIONS ====================", flush=True)
        ablation_cats = resolve_categories(args.ablation_categories)
        ablation_data = run_controlled_ablations(
            dataset_root=dataset_root,
            categories=ablation_cats,
            coreset_ratios=tuple(args.ablation_ratios),
            base_cfg=cfg,
            artifacts_root=args.artifacts_root,
            device=args.device,
            verbose=True,
        )
        write_ablation_summary(args.results_dir, ablation_data)
        print("\n--- Ablation Macro Summary ---", flush=True)
        print(json.dumps(ablation_data["by_experiment_macro"], indent=2), flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
