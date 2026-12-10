"""CLI to train, calibrate, reload-verify, and evaluate Authentic EfficientAD-M on MVTec AD.

Examples:
    # Pilot run on bottle to measure RTX 3050 VRAM & speed:
    python scripts/train_efficientad.py --categories bottle --train-steps 10000 --batch-size 1

    # Full 15-category training + reload evaluation + visual sample export:
    python scripts/train_efficientad.py --categories all --train-steps 15000 --batch-size 1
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
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data import MVTEC_CATEGORIES, MVTecDataset, resolve_categories, resolve_dataset_root
from src.models.efficientad import (
    EfficientADDetector,
    EfficientADTrainConfig,
    ImagenettePenaltyDataset,
    ensure_imagenette_dataset,
    ensure_teacher_medium_weights,
    evaluate_efficientad_category,
    train_efficientad_category,
)


def save_representative_samples(
    detector: EfficientADDetector,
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
        normalization="zero_one",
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
    cached: list[tuple[dict[str, Any], Any]] = []

    for idx in selected_indices:
        sample = ds_test[idx]
        orig_hw = (int(sample["original_size"][0].item()), int(sample["original_size"][1].item()))
        pred = detector.predict(sample["image_path"], original_size=orig_hw)
        cached.append((sample, pred))
        vmax_candidates.append(float(np.percentile(pred.anomaly_map, 99.8)))

    vmax = max(vmax_candidates + [1e-4])

    for row_idx, (sample, pred) in enumerate(cached):
        from PIL import Image

        with Image.open(sample["image_path"]) as raw:
            orig_rgb = np.asarray(raw.convert("RGB"), dtype=np.float32) / 255.0
        gt_mask = sample["original_mask"].squeeze(0).numpy()
        amap = pred.anomaly_map

        # Heat overlay using jet colormap
        norm_map = np.clip(amap / vmax, 0.0, 1.0)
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
                ax.imshow(img_data, cmap="jet", vmin=0.0, vmax=vmax)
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
    plt.suptitle(f"EfficientAD-M Reloaded Inference Samples — {category}", fontsize=13, fontweight="bold")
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
    # Sort deterministically by MVTEC_CATEGORIES order
    order = {c: i for i, c in enumerate(MVTEC_CATEGORIES)}
    ordered = sorted(records, key=lambda r: order.get(r["category"], 999))
    macro = compute_macro_average(ordered)

    payload = {
        "model": "efficientad_m",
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
        "train_duration_s",
        "peak_vram_mb",
        "train_steps",
    ]
    with (results_dir / "metrics_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields, extrasaction="ignore")
        writer.writeheader()
        for rec in ordered:
            writer.writerow(rec)
        writer.writerow({"category": "MACRO_AVERAGE", **macro})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train and evaluate Authentic EfficientAD-M.")
    parser.add_argument(
        "--categories",
        nargs="+",
        default=["bottle"],
        help="One or more MVTec AD category names, or 'all' for all 15 categories.",
    )
    parser.add_argument("--dataset-root", type=Path, default=None)
    parser.add_argument("--artifacts-root", type=Path, default=Path("artifacts") / "efficientad")
    parser.add_argument("--results-dir", type=Path, default=Path("results") / "efficientad")
    parser.add_argument("--train-steps", type=int, default=10000)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--p-hard", type=float, default=0.999)
    parser.add_argument("--target-fpr", type=float, default=0.05)
    parser.add_argument("--pixel-target-fpr", type=float, default=0.01)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-log-interval", type=int, default=500)
    parser.add_argument("--penalty-num-workers", type=int, default=2)
    parser.add_argument("--no-amp", action="store_true", help="Disable CUDA AMP mixed precision.")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args(argv)

    categories = (
        resolve_categories("all")
        if len(args.categories) == 1 and args.categories[0] == "all"
        else resolve_categories(args.categories)
    )
    dataset_root = resolve_dataset_root(args.dataset_root)

    teacher_path = ensure_teacher_medium_weights(args.artifacts_root / "pretrained_weights")
    imagenette_dir = ensure_imagenette_dataset(args.artifacts_root / "pretraining_data")
    penalty_ds = ImagenettePenaltyDataset(imagenette_dir, image_size=(256, 256))

    cfg = EfficientADTrainConfig(
        image_size=(256, 256),
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        train_steps=args.train_steps,
        lr=args.lr,
        weight_decay=args.weight_decay,
        p_hard=args.p_hard,
        target_fpr=args.target_fpr,
        pixel_target_fpr=args.pixel_target_fpr,
        val_ratio=args.val_ratio,
        seed=args.seed,
        use_amp=not args.no_amp,
        penalty_num_workers=args.penalty_num_workers,
        val_log_interval=args.val_log_interval,
    )

    # Load any previously recorded category metrics so partial/resumed runs merge cleanly
    summary_file = args.results_dir / "metrics_summary.json"
    existing_by_cat: dict[str, dict[str, Any]] = {}
    if summary_file.is_file():
        old = json.loads(summary_file.read_text(encoding="utf-8"))
        for rec in old.get("categories", []):
            existing_by_cat[rec["category"]] = rec

    for cat in categories:
        cat_ckpt_dir = args.artifacts_root / cat
        ckpt_exists = (cat_ckpt_dir / "checkpoint.pt").is_file() and (cat_ckpt_dir / "config.json").is_file()

        if args.skip_existing and ckpt_exists and cat in existing_by_cat:
            print(f"\n=== [{cat}] Skipping (already trained & evaluated) ===", flush=True)
            continue

        print(f"\n==================== [{cat}] Training EfficientAD-M ====================", flush=True)
        _, train_summary = train_efficientad_category(
            category=cat,
            cfg=cfg,
            dataset_root=dataset_root,
            artifact_dir=cat_ckpt_dir,
            teacher_weights_path=teacher_path,
            penalty_dataset=penalty_ds,
            device=args.device,
            verbose=True,
        )

        # Explicitly reload detector from saved checkpoint before official test evaluation
        reloaded = EfficientADDetector.load(cat_ckpt_dir, device=args.device)
        eval_metrics = evaluate_efficientad_category(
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
            "train_steps": train_summary["train_steps"],
            "batch_size": train_summary["batch_size"],
            "use_amp": train_summary["use_amp"],
            "train_duration_s": train_summary["train_duration_s"],
            "steps_per_sec": train_summary["steps_per_sec"],
            "peak_vram_mb": train_summary["peak_vram_mb"],
            "image_threshold": train_summary["image_threshold"],
            "pixel_threshold": train_summary["pixel_threshold"],
            "final_train_loss": train_summary["final_train_loss"],
            "final_val_loss": train_summary["final_val_loss"],
            "sample_predictions": sample_info["samples"],
        }
        existing_by_cat[cat] = merged

        # Persist per-category history separately + update cumulative summary immediately
        hist_dir = args.results_dir / "histories"
        hist_dir.mkdir(parents=True, exist_ok=True)
        (hist_dir / f"{cat}_history.json").write_text(
            json.dumps(train_summary["history"], indent=2) + "\n", encoding="utf-8"
        )
        write_results_summary(args.results_dir, list(existing_by_cat.values()))

        print(
            f"[{cat}] TEST RESULTS (Reloaded): "
            f"ImgAUROC={eval_metrics['image_auroc']:.4f} | "
            f"PixAUROC={eval_metrics['pixel_auroc']:.4f} | "
            f"ImgF1={eval_metrics['image_f1']:.4f} | "
            f"PixF1={eval_metrics['pixel_f1']:.4f} | "
            f"Latency={eval_metrics['inference_time_ms']:.2f}ms | "
            f"VRAM={train_summary['peak_vram_mb']:.1f}MB",
            flush=True,
        )

    macro = compute_macro_average(list(existing_by_cat.values()))
    print("\n==================== MACRO AVERAGE SUMMARY ====================")
    print(json.dumps(macro, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
