"""CLI to fit, calibrate, reload-verify, and evaluate PaDiM on MVTec AD.

Examples:
    # Pilot run on bottle:
    python scripts/train_padim.py --categories bottle

    # Full 15-category fitting + reload verification + evaluation + sample export:
    python scripts/train_padim.py --categories all
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data import MVTEC_CATEGORIES, MVTecDataset, resolve_categories, resolve_dataset_root
from src.models.padim import (
    PaDiMConfig,
    PaDiMDetector,
    evaluate_padim_category,
    fit_padim_category,
)


def verify_reload_parity(
    in_memory_detector: PaDiMDetector,
    reloaded_detector: PaDiMDetector,
    category: str,
    dataset_root: Path,
) -> dict[str, Any]:
    """Verify reloaded artifact reproduces identical predictions to the in-memory model."""
    ds_test = MVTecDataset(
        category=category,
        split="test",
        root=dataset_root,
        image_size=reloaded_detector.config.preprocessing.image_size,
        normalization=reloaded_detector.config.preprocessing.normalization,
        include_original_mask=False,
    )
    normal_idx = next(i for i, r in enumerate(ds_test.samples) if r.label == 0)
    anom_idx = next(i for i, r in enumerate(ds_test.samples) if r.label == 1)

    checks: list[dict[str, Any]] = []
    max_score_diff = 0.0
    max_map_diff = 0.0

    for idx in (normal_idx, anom_idx):
        rec = ds_test.samples[idx]
        pred_mem = in_memory_detector.predict(rec.image_path)
        pred_rel = reloaded_detector.predict(rec.image_path)

        score_diff = abs(pred_mem.anomaly_score - pred_rel.anomaly_score)
        map_diff = float(np.max(np.abs(pred_mem.anomaly_map - pred_rel.anomaly_map)))
        max_score_diff = max(max_score_diff, score_diff)
        max_map_diff = max(max_map_diff, map_diff)

        if score_diff > 1e-4 or map_diff > 1e-4 or pred_mem.status != pred_rel.status:
            raise AssertionError(
                f"Reload parity check failed for {category}/{rec.image_path.name}: "
                f"score_diff={score_diff:.6e}, map_diff={map_diff:.6e}"
            )

        checks.append(
            {
                "image": rec.image_path.name,
                "label": int(rec.label),
                "defect_type": rec.defect_type,
                "status": pred_rel.status,
                "anomaly_score": round(pred_rel.anomaly_score, 6),
                "score_diff": float(score_diff),
                "map_diff": float(map_diff),
                "inference_time_ms": round(pred_rel.inference_time_ms, 3),
            }
        )

    return {
        "category": category,
        "parity_ok": True,
        "max_score_diff": float(max_score_diff),
        "max_map_diff": float(max_map_diff),
        "samples": checks,
    }


def save_representative_samples(
    detector: PaDiMDetector,
    category: str,
    dataset_root: Path,
    out_path: Path,
) -> dict[str, Any]:
    """Run reloaded detector on 1 normal & 2 anomalous test images and save visual comparison."""
    ds_test = MVTecDataset(
        category=category,
        split="test",
        root=dataset_root,
        image_size=detector.config.preprocessing.image_size,
        normalization=detector.config.preprocessing.normalization,
        include_original_mask=True,
    )

    normal_idx = next(i for i, r in enumerate(ds_test.samples) if r.label == 0)
    anom_indices = [i for i, r in enumerate(ds_test.samples) if r.label == 1]
    selected_indices = [normal_idx, anom_indices[0]]
    if len(anom_indices) > 1:
        selected_indices.append(anom_indices[len(anom_indices) // 2])

    fig, axes = plt.subplots(len(selected_indices), 4, figsize=(15, 3.5 * len(selected_indices)))
    if len(selected_indices) == 1:
        axes = np.expand_dims(axes, axis=0)

    sample_logs: list[dict[str, Any]] = []
    vmax_candidates: list[float] = []
    vmin_candidates: list[float] = []
    cached: list[tuple[dict[str, Any], Any]] = []

    for idx in selected_indices:
        sample = ds_test[idx]
        orig_hw = (int(sample["original_size"][0].item()), int(sample["original_size"][1].item()))
        pred = detector.predict(sample["image_path"], original_size=orig_hw)
        cached.append((sample, pred))
        vmin_candidates.append(float(np.percentile(pred.anomaly_map, 1.0)))
        vmax_candidates.append(float(np.percentile(pred.anomaly_map, 99.8)))

    vmin = min(vmin_candidates)
    vmax = max(vmax_candidates + [vmin + 1e-4])

    for row_idx, (sample, pred) in enumerate(cached):
        with Image.open(sample["image_path"]) as raw:
            orig_rgb = np.asarray(raw.convert("RGB"), dtype=np.float32) / 255.0
        gt_mask = sample["original_mask"].squeeze(0).numpy()
        amap = pred.anomaly_map

        norm_map = np.clip((amap - vmin) / max(vmax - vmin, 1e-6), 0.0, 1.0)
        heat = plt.cm.jet(norm_map)[..., :3]
        overlay = np.clip(0.55 * orig_rgb + 0.45 * heat, 0.0, 1.0)

        panels = [
            (orig_rgb, f"{category} ({sample['defect_type']})\nTrue={'Anomaly' if sample['label'] else 'Normal'}", None),
            (gt_mask, f"Ground Truth Mask\n{gt_mask.shape[0]}x{gt_mask.shape[1]}", "gray"),
            (amap, f"Anomaly Map (Pred={pred.status})\nscore={pred.anomaly_score:.4f} | {pred.inference_time_ms:.1f}ms", "jet"),
            (overlay, f"Heatmap Overlay\nthresh={pred.image_threshold:.4f}" if pred.image_threshold else "Heatmap Overlay", None),
        ]
        for col_idx, (img_data, title, cmap) in enumerate(panels):
            ax = axes[row_idx, col_idx]
            if cmap == "jet":
                ax.imshow(img_data, cmap="jet", vmin=vmin, vmax=vmax)
            elif cmap == "gray":
                ax.imshow(img_data, cmap="gray", vmin=0.0, vmax=1.0)
            else:
                ax.imshow(img_data)
            ax.set_title(title, fontsize=9)
            ax.axis("off")

        sample_logs.append(
            {
                "image_path": Path(sample["image_path"]).name,
                "true_label": int(sample["label"]),
                "defect_type": sample["defect_type"],
                **pred.to_summary_dict(),
            }
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.suptitle(f"PaDiM (ResNet-18, d=100) Reloaded Inference Samples — {category}", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return {"category": category, "figure_path": str(out_path), "samples": sample_logs}


def compute_macro_average(per_category_metrics: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute unweighted Macro Average across evaluated categories (standard MVTec AD)."""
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
    ]
    macro: dict[str, Any] = {
        "aggregation": "macro_average",
        "num_categories": len(per_category_metrics),
    }
    for k in keys:
        vals = [m[k] for m in per_category_metrics if m.get(k) is not None]
        macro[k] = round(float(np.mean(vals)), 6) if vals else None
    return macro


def write_results_summary(
    results_dir: Path,
    records: list[dict[str, Any]],
) -> None:
    """Persist per-category + Macro Average metrics as JSON and CSV."""
    results_dir.mkdir(parents=True, exist_ok=True)
    order = {c: i for i, c in enumerate(MVTEC_CATEGORIES)}
    ordered = sorted(records, key=lambda r: order.get(r["category"], 999))
    macro = compute_macro_average(ordered)

    payload = {
        "model": "padim",
        "macro_average": macro,
        "categories": ordered,
    }
    (results_dir / "metrics_summary.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )

    csv_fields = [
        "category",
        "image_auroc",
        "pixel_auroc",
        "image_f1",
        "image_precision",
        "image_recall",
        "pixel_f1",
        "pixel_precision",
        "pixel_recall",
        "inference_time_ms",
        "fit_duration_s",
        "peak_vram_mb",
        "reduced_dim",
    ]
    with (results_dir / "metrics_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields, extrasaction="ignore")
        writer.writeheader()
        for rec in ordered:
            writer.writerow(rec)
        writer.writerow({"category": "MACRO_AVERAGE", **macro})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fit and evaluate PaDiM on MVTec AD.")
    parser.add_argument(
        "--categories",
        nargs="+",
        default=["bottle"],
        help="One or more MVTec AD category names, or 'all' for all 15 categories.",
    )
    parser.add_argument("--dataset-root", type=Path, default=None)
    parser.add_argument("--artifacts-root", type=Path, default=Path("artifacts") / "padim")
    parser.add_argument("--results-dir", type=Path, default=Path("results") / "padim")
    parser.add_argument("--backbone", type=str, default="resnet18")
    parser.add_argument("--layers", nargs="+", default=["layer1", "layer2", "layer3"])
    parser.add_argument("--reduced-dim", type=int, default=100)
    parser.add_argument("--eps", type=float, default=0.01)
    parser.add_argument("--gaussian-sigma", type=float, default=4.0)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--target-fpr", type=float, default=0.05)
    parser.add_argument("--pixel-target-fpr", type=float, default=0.01)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args(argv)

    categories = (
        resolve_categories("all")
        if len(args.categories) == 1 and args.categories[0] == "all"
        else resolve_categories(args.categories)
    )
    dataset_root = resolve_dataset_root(args.dataset_root)

    cfg = PaDiMConfig(
        backbone=args.backbone,
        layers=tuple(args.layers),
        reduced_dim=args.reduced_dim,
        eps=args.eps,
        gaussian_sigma=args.gaussian_sigma,
        image_size=(args.image_size, args.image_size),
        center_crop=None,
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        val_ratio=args.val_ratio,
        seed=args.seed,
        target_fpr=args.target_fpr,
        pixel_target_fpr=args.pixel_target_fpr,
        pretrained=True,
    )

    summary_file = args.results_dir / "metrics_summary.json"
    existing_by_cat: dict[str, dict[str, Any]] = {}
    if summary_file.is_file():
        old = json.loads(summary_file.read_text(encoding="utf-8"))
        for rec in old.get("categories", []):
            existing_by_cat[rec["category"]] = rec

    reload_file = args.results_dir / "reload_check.json"
    reload_by_cat: dict[str, dict[str, Any]] = {}
    if reload_file.is_file():
        old_rel = json.loads(reload_file.read_text(encoding="utf-8"))
        for rec in old_rel.get("categories", []):
            reload_by_cat[rec["category"]] = rec

    for cat in categories:
        cat_ckpt_dir = args.artifacts_root / cat
        ckpt_exists = (cat_ckpt_dir / "stats.pt").is_file() and (cat_ckpt_dir / "config.json").is_file()

        if args.skip_existing and ckpt_exists and cat in existing_by_cat:
            print(f"\n=== [{cat}] Skipping (already fitted & evaluated) ===", flush=True)
            continue

        print(f"\n==================== [{cat}] Fitting PaDiM ====================", flush=True)
        in_mem_detector, fit_summary = fit_padim_category(
            category=cat,
            cfg=cfg,
            dataset_root=dataset_root,
            artifact_dir=cat_ckpt_dir,
            device=args.device,
            verbose=True,
        )

        # Reload from saved stats.pt + config.json and verify parity before evaluation
        reloaded = PaDiMDetector.load(cat_ckpt_dir, device=args.device)
        parity_info = verify_reload_parity(
            in_memory_detector=in_mem_detector,
            reloaded_detector=reloaded,
            category=cat,
            dataset_root=dataset_root,
        )
        reload_by_cat[cat] = parity_info

        eval_metrics = evaluate_padim_category(
            detector=reloaded,
            category=cat,
            dataset_root=dataset_root,
            eval_batch_size=args.eval_batch_size,
        )

        sample_info = save_representative_samples(
            detector=reloaded,
            category=cat,
            dataset_root=dataset_root,
            out_path=args.results_dir / "samples" / f"{cat}_samples.png",
        )

        merged = {
            **eval_metrics,
            "backbone": cfg.backbone,
            "layers": list(cfg.layers),
            "reduced_dim": fit_summary["reduced_dim"],
            "feature_map_hw": fit_summary["feature_map_hw"],
            "train_samples": fit_summary["train_samples"],
            "val_samples": fit_summary["val_samples"],
            "fit_duration_s": fit_summary["fit_duration_s"],
            "peak_vram_mb": fit_summary["peak_vram_mb"],
            "image_threshold": fit_summary["image_threshold"],
            "pixel_threshold": fit_summary["pixel_threshold"],
            "sample_predictions": sample_info["samples"],
        }
        existing_by_cat[cat] = merged

        write_results_summary(args.results_dir, list(existing_by_cat.values()))
        order = {c: i for i, c in enumerate(MVTEC_CATEGORIES)}
        ordered_reload = sorted(reload_by_cat.values(), key=lambda r: order.get(r["category"], 999))
        reload_file.write_text(
            json.dumps({"model": "padim", "categories": ordered_reload}, indent=2) + "\n",
            encoding="utf-8",
        )

        print(
            f"[{cat}] TEST RESULTS (Reloaded): "
            f"ImgAUROC={eval_metrics['image_auroc']:.4f} | "
            f"PixAUROC={eval_metrics['pixel_auroc']:.4f} | "
            f"ImgF1={eval_metrics['image_f1']:.4f} | "
            f"PixF1={eval_metrics['pixel_f1']:.4f} | "
            f"Latency={eval_metrics['inference_time_ms']:.2f}ms | "
            f"ParityDiff={parity_info['max_map_diff']:.2e}",
            flush=True,
        )

    macro = compute_macro_average(list(existing_by_cat.values()))
    print("\n==================== MACRO AVERAGE SUMMARY ====================")
    print(json.dumps(macro, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
