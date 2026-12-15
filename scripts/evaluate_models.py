#!/usr/bin/env python
"""Shared evaluation pipeline for Autoencoder, PaDiM, PatchCore (and EfficientAD).

Every model is reloaded from its saved artifacts through the common
`BaseAnomalyDetector.load()` / `predict()` contract (src/models/base.py) and evaluated on the
SAME official MVTec AD test split, for all 15 categories.

Per (model, category) it writes (under --out-dir/<model>/):
    per_image/<category>.csv       one row per test image (score, label, prediction, timings)
    category_json/<category>.json  all metrics + thresholds + timing + memory for the category
    samples/<category>.npz         down-sampled anomaly maps of fixed sample images (for visuals)
    run_info.json                  hardware / library versions / measurement protocol

Thresholds are NEVER chosen on the test set:
    * image_threshold / pixel_threshold come from the normal-only validation calibration that is
      stored in each model's config.json (quantile of normal val scores, see docs/model_interface.md);
    * the image threshold is additionally RE-COMPUTED here from fresh validation predictions as a
      cross-check (`thr_rel_diff` in the output).

Example
-------
    python scripts/evaluate_models.py \
        --repo-root /content/repo --dataset-root /content/mvtec_ad \
        --artifacts-root /content/artifacts --out-dir /content/eval_results
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

MODEL_REGISTRY = {
    "autoencoder": ("src.models.autoencoder", "AutoencoderDetector"),
    "padim": ("src.models.padim", "PaDiMDetector"),
    "patchcore": ("src.models.patchcore", "PatchCoreDetector"),
    "efficientad": ("src.models.efficientad", "EfficientADDetector"),
}
CORE_MODELS = ("autoencoder", "padim", "patchcore")
SAMPLE_MAP_SIZE = 256  # visual-only down-sampling of saved sample maps


# --------------------------------------------------------------------------------------- utils
def find_dataset_root(path: str | Path) -> Path:
    """Return the folder that directly contains the 15 category folders."""
    path = Path(path)
    for cand in [path, *[p for p in path.iterdir() if p.is_dir()]]:
        if (cand / "bottle" / "test").is_dir():
            return cand
    raise FileNotFoundError(f"Could not find MVTec category folders under {path}")


def find_artifact_dirs(model_root: Path) -> dict[str, Path]:
    """Map category -> artifact dir by scanning config.json files (layout-agnostic)."""
    found: dict[str, Path] = {}
    for cfg in sorted(model_root.rglob("config.json")):
        try:
            data = json.loads(cfg.read_text())
        except Exception:
            continue
        cat = data.get("category")
        if isinstance(cat, str):
            found[cat] = cfg.parent
    return found


def dir_size_mb(path: Path) -> float:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1e6


def load_gt_mask(rec, shape_hw: tuple[int, int]) -> np.ndarray:
    if rec.mask_path is None:
        return np.zeros(shape_hw, dtype=bool)
    with Image.open(rec.mask_path) as im:
        return np.asarray(im.convert("L")) > 0


def resize_map(amap: np.ndarray, size_hw: tuple[int, int]) -> np.ndarray:
    im = Image.fromarray(np.asarray(amap, dtype=np.float32), mode="F")
    return np.asarray(im.resize((size_hw[1], size_hw[0]), Image.BILINEAR), dtype=np.float32)


def get_detector_cls(model: str):
    import importlib
    module, cls = MODEL_REGISTRY[model]
    return getattr(importlib.import_module(module), cls)


def sync(torch, device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def rss_mb() -> float | None:
    try:
        import psutil
        return psutil.Process(os.getpid()).memory_info().rss / 1e6
    except Exception:
        return None


# --------------------------------------------------------------------------- category evaluation
def pick_common_samples(records) -> dict[str, int]:
    """Model-independent sample images (same for every model => fair visual comparison)."""
    sel: dict[str, int] = {}
    normals = [i for i, r in enumerate(records) if r.label == 0]
    for k, i in enumerate(normals[:2]):
        sel[f"normal_{k}"] = i
    seen: set[str] = set()
    for i, r in enumerate(records):
        if r.label == 1 and r.defect_type not in seen and len(seen) < 2:
            sel[f"anomaly_{len(seen)}"] = i
            seen.add(r.defect_type)
    return sel


def evaluate_category(model, category, art_dir, dataset_root, out_dir, args, torch, device) -> dict:
    from src.data.mvtec import discover_test_records, split_train_val_records
    from src.evaluation.metrics import PixelAccumulator, image_level_metrics
    from src.models.base import calibrate_quantile_threshold

    DetCls = get_detector_cls(model)

    # ---- load (and measure load footprint) -------------------------------------------------
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    gpu_before = torch.cuda.memory_allocated(device) / 1e6 if device.type == "cuda" else 0.0
    rss_before = rss_mb()
    t0 = time.perf_counter()
    det = DetCls.load(art_dir, device=device)
    load_s = time.perf_counter() - t0
    gpu_loaded = (torch.cuda.memory_allocated(device) / 1e6 - gpu_before) if device.type == "cuda" else 0.0
    rss_after = rss_mb()
    cpu_loaded = (rss_after - rss_before) if (rss_after is not None and rss_before is not None) else None
    thr_cfg = det.config.thresholds
    op = thr_cfg.comparison_op

    test_recs = discover_test_records(dataset_root, category)
    sample_idx = pick_common_samples(test_recs)

    # ---- warm-up (not timed) ---------------------------------------------------------------
    for r in test_recs[: args.warmup]:
        det.predict(str(r.image_path))
    sync(torch, device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    # ---- validation re-calibration check (normal-only val, never test) ---------------------
    thr_recomputed = None
    if not args.skip_val_check:
        _, val_recs = split_train_val_records(dataset_root, category, args.val_ratio, args.seed)
        val_scores = np.array([det.predict(str(r.image_path)).anomaly_score for r in val_recs])
        thr_recomputed = float(calibrate_quantile_threshold(
            val_scores, target_fpr=thr_cfg.target_fpr, quantile_method=thr_cfg.quantile_method))
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)  # peak memory reported for TEST inference only

    # ---- test inference ---------------------------------------------------------------------
    scores, wall_ms, internal_ms, maps, masks = [], [], [], [], []
    for r in test_recs:
        sync(torch, device)
        t = time.perf_counter()
        res = det.predict(str(r.image_path))
        sync(torch, device)
        wall_ms.append((time.perf_counter() - t) * 1000.0)
        internal_ms.append(float(res.inference_time_ms))
        scores.append(float(res.anomaly_score))
        amap = np.asarray(res.anomaly_map, dtype=np.float32)
        gt = load_gt_mask(r, amap.shape)
        if gt.shape != amap.shape:  # safety net, should not trigger (maps are at original_size)
            amap = resize_map(amap, gt.shape)
        maps.append(amap)
        masks.append(gt)
    gpu_peak = torch.cuda.max_memory_allocated(device) / 1e6 if device.type == "cuda" else 0.0

    scores_a = np.array(scores)
    labels = np.array([r.label for r in test_recs])

    # ---- operating thresholds (validation-only provenance) ---------------------------------
    img_thr = thr_cfg.image_threshold
    thr_source = "stored_config(normal_val_quantile)"
    if args.threshold_source == "recompute" and thr_recomputed is not None:
        img_thr, thr_source = thr_recomputed, "recomputed_on_val"
    if img_thr is None:
        img_thr, thr_source = thr_recomputed, "recomputed_on_val(fallback)"
    if img_thr is None:
        raise RuntimeError(f"No image threshold available for {model}/{category}")
    pix_thr = thr_cfg.pixel_threshold

    # ---- metrics -----------------------------------------------------------------------------
    m = image_level_metrics(labels, scores_a, img_thr, op)
    lo = float(min(a.min() for a in maps))
    hi = float(max(a.max() for a in maps))
    acc = PixelAccumulator(lo=lo, hi=hi, pixel_threshold=pix_thr, op=op)
    for a, g in zip(maps, masks):
        acc.add(a, g)
    m.update(acc.result())

    # ---- samples for visuals (common + model-specific failure cases) -----------------------
    tags = dict(sample_idx)
    anom_ids = np.where(labels == 1)[0]
    norm_ids = np.where(labels == 0)[0]
    if len(anom_ids):
        tags["worst_FN"] = int(anom_ids[np.argmin(scores_a[anom_ids])])
    if len(norm_ids):
        tags["worst_FP"] = int(norm_ids[np.argmax(scores_a[norm_ids])])
    sample_dir = out_dir / model / "samples"
    sample_dir.mkdir(parents=True, exist_ok=True)
    npz = {tag: resize_map(maps[i], (SAMPLE_MAP_SIZE, SAMPLE_MAP_SIZE)).astype(np.float16)
           for tag, i in tags.items()}
    np.savez_compressed(sample_dir / f"{category}.npz", **npz)

    # ---- per-image table -----------------------------------------------------------------------
    inv_tags: dict[int, str] = {}
    for t_, i_ in tags.items():  # one image can carry several tags (e.g. anomaly_0 AND worst_FN)
        inv_tags[i_] = f"{inv_tags[i_]};{t_}" if i_ in inv_tags else t_
    pred = scores_a > img_thr if op == ">" else scores_a >= img_thr
    df = pd.DataFrame({
        "model": model, "category": category,
        "defect_type": [r.defect_type for r in test_recs],
        "image_path": [str(r.image_path) for r in test_recs],
        "mask_path": [str(r.mask_path) if r.mask_path else "" for r in test_recs],
        "label": labels, "score": scores_a, "pred": pred.astype(int),
        "time_wall_ms": wall_ms, "time_internal_ms": internal_ms,
        "sample_tag": [inv_tags.get(i, "") for i in range(len(test_recs))],
    })
    (out_dir / model / "per_image").mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / model / "per_image" / f"{category}.csv", index=False)

    summary = {
        "model": model, "category": category,
        **m,
        "image_threshold": float(img_thr), "pixel_threshold": None if pix_thr is None else float(pix_thr),
        "comparison_op": op, "threshold_source": thr_source,
        "target_fpr": thr_cfg.target_fpr, "pixel_target_fpr": thr_cfg.pixel_target_fpr,
        "num_val_samples_cfg": thr_cfg.num_val_samples,
        "thr_recomputed_from_val": thr_recomputed,
        "thr_rel_diff": (abs(thr_recomputed - img_thr) / max(abs(img_thr), 1e-12)
                         if thr_recomputed is not None else None),
        "scoring_method": det.config.scoring_method,
        "latency_wall_ms_mean": float(np.mean(wall_ms)),
        "latency_wall_ms_median": float(np.median(wall_ms)),
        "latency_wall_ms_p95": float(np.percentile(wall_ms, 95)),
        "latency_internal_ms_mean": float(np.mean(internal_ms)),
        "gpu_mem_loaded_mb": gpu_loaded, "gpu_mem_peak_mb": gpu_peak,
        "cpu_rss_loaded_mb": cpu_loaded, "artifact_size_mb": dir_size_mb(Path(art_dir)),
        "load_time_s": load_s,
    }
    (out_dir / model / "category_json").mkdir(parents=True, exist_ok=True)
    (out_dir / model / "category_json" / f"{category}.json").write_text(json.dumps(summary, indent=2))

    del det, maps, masks
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return summary


# ------------------------------------------------------------------------------------------ main
def write_run_info(out_dir: Path, model: str, args, torch, device) -> None:
    info = {
        "model": model,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "torch": torch.__version__, "python": platform.python_version(),
        "batch_size": 1,
        "warmup_images": args.warmup,
        "timing_protocol": (
            "Single image per call (batch size 1) through detector.predict(image_path). "
            "Wall-clock via time.perf_counter() with torch.cuda.synchronize() before and after; "
            "INCLUDES image decode, preprocessing, model forward, anomaly-map alignment to the "
            "original image size and device->host copy. 'internal' latency is the model's own "
            "inference_time_ms (forward + alignment only). Warm-up calls are excluded."),
        "memory_protocol": (
            "gpu_mem_loaded_mb = torch.cuda.memory_allocated() delta caused by DetCls.load(); "
            "gpu_mem_peak_mb = torch.cuda.max_memory_allocated() during test inference (peak stats "
            "reset after load/warm-up/validation check); cpu_rss_loaded_mb = process RSS delta after "
            "load (psutil); artifact_size_mb = size of the artifact folder on disk."),
        "val_ratio": args.val_ratio, "seed": args.seed,
    }
    (out_dir / model).mkdir(parents=True, exist_ok=True)
    (out_dir / model / "run_info.json").write_text(json.dumps(info, indent=2))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo-root", default=".")
    ap.add_argument("--dataset-root", required=True)
    ap.add_argument("--artifacts-root", required=True, help="folder with one sub-folder per model")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--models", nargs="+", default=list(MODEL_REGISTRY), choices=list(MODEL_REGISTRY))
    ap.add_argument("--categories", nargs="+", default=["all"])
    ap.add_argument("--device", default=None)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--val-ratio", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--threshold-source", choices=["stored", "recompute"], default="stored")
    ap.add_argument("--skip-val-check", action="store_true")
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args(argv)

    sys.path.insert(0, str(Path(args.repo_root).resolve()))
    import torch
    from src.data.constants import MVTEC_CATEGORIES

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    dataset_root = find_dataset_root(args.dataset_root)
    cats = list(MVTEC_CATEGORIES) if args.categories == ["all"] else args.categories
    out_dir = Path(args.out_dir)
    print(f"device={device}  dataset_root={dataset_root}  categories={len(cats)}")

    for model in args.models:
        model_root = Path(args.artifacts_root) / model
        if not model_root.is_dir():
            print(f"[skip] no artifacts folder for {model}: {model_root}")
            continue
        art_dirs = find_artifact_dirs(model_root)
        missing = [c for c in cats if c not in art_dirs]
        if missing:
            print(f"[warn] {model}: artifacts missing for {missing}")
        write_run_info(out_dir, model, args, torch, device)
        for cat in cats:
            if cat not in art_dirs:
                continue
            done = out_dir / model / "category_json" / f"{cat}.json"
            if args.skip_existing and done.is_file():
                print(f"[done] {model}/{cat} (skip)")
                continue
            t0 = time.time()
            s = evaluate_category(model, cat, art_dirs[cat], dataset_root, out_dir, args, torch, device)
            print(f"{model:12s} {cat:11s} imgAUROC={s['image_auroc']:.4f} pixAUROC={s['pixel_auroc']:.4f} "
                  f"F1={s['image_f1']:.4f} lat={s['latency_wall_ms_mean']:.1f}ms "
                  f"thr_diff={s['thr_rel_diff']} ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
