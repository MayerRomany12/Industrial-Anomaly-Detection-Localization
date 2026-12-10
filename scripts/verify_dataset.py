"""Verify MVTec AD dataset integrity across all 15 categories and export statistics.

This script performs read-only verification of the local MVTec AD directory:
1. Confirms all 15 expected category directories and required subfolders exist.
2. Discovers image and mask file extensions independently (case-insensitive).
3. Checks for duplicate stems strictly within each individual subfolder
   (e.g., inside each `test/<defect_type>` and `ground_truth/<defect_type>`).
4. Runs `PIL.Image.verify()` followed by reopening and `img.load()` on every
   image and mask to guarantee full pixel decodability.
5. Performs bidirectional mask matching (`<stem>` <-> `<stem>_mask`), checking
   for missing masks, orphan masks/folders, and native `(width, height)` equality.
6. Exits with code 1 if any critical integrity error is detected.
7. Writes `docs/dataset_stats.json` and `docs/dataset_summary.md` on success
   (unless `--no-write-docs` is passed).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image

MVTEC_CATEGORIES: tuple[str, ...] = (
    "bottle",
    "cable",
    "capsule",
    "carpet",
    "grid",
    "hazelnut",
    "leather",
    "metal_nut",
    "pill",
    "screw",
    "tile",
    "toothbrush",
    "transistor",
    "wood",
    "zipper",
)

SUPPORTED_IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
)


def _list_image_files(folder: Path) -> list[Path]:
    """Return sorted supported image files directly inside `folder`."""
    return sorted(
        p
        for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
    )


def _verify_and_decode_image(path: Path) -> tuple[tuple[int, int], str]:
    """Run PIL verify() then reopen + load() to confirm full pixel decoding.

    Returns:
        ((height, width), color_mode)
    """
    with Image.open(path) as img:
        img.verify()

    with Image.open(path) as img:
        img.load()
        width, height = img.size
        mode = img.mode
    return (height, width), mode


def _index_by_stem(
    files: list[Path],
    folder_label: str,
    errors: list[str],
    strip_mask_suffix: bool = False,
) -> dict[str, Path]:
    """Build a stem -> Path map scoped to a single folder, flagging duplicates."""
    stem_map: dict[str, Path] = {}
    for file_path in files:
        stem = file_path.stem
        if strip_mask_suffix:
            if not stem.endswith("_mask"):
                errors.append(
                    f"[Invalid mask name] {folder_label}/{file_path.name} does not end with '_mask'."
                )
                continue
            stem = stem[: -len("_mask")]

        if stem in stem_map:
            errors.append(
                f"[Duplicate stem] '{stem}' appears multiple times in {folder_label}: "
                f"{stem_map[stem].name} and {file_path.name}"
            )
            continue
        stem_map[stem] = file_path
    return stem_map


def verify_mvtec_dataset(dataset_root: Path) -> tuple[dict[str, Any], list[str]]:
    """Verify all 15 MVTec AD categories and collect dataset statistics.

    Returns:
        (stats_dict, critical_errors)
    """
    errors: list[str] = []
    if not dataset_root.exists() or not dataset_root.is_dir():
        return {}, [f"[Missing dataset root] Directory not found: {dataset_root}"]

    categories_stats: dict[str, Any] = {}
    totals = {
        "categories": 0,
        "train_good": 0,
        "test_good": 0,
        "test_anomalous": 0,
        "test_total": 0,
        "ground_truth_masks": 0,
        "total_images": 0,
        "defect_types_total": 0,
    }
    global_image_extensions: Counter[str] = Counter()
    global_mask_extensions: Counter[str] = Counter()

    for category in MVTEC_CATEGORIES:
        cat_dir = dataset_root / category
        if not cat_dir.is_dir():
            errors.append(f"[Missing category] Expected folder not found: {cat_dir}")
            continue

        train_good_dir = cat_dir / "train" / "good"
        test_dir = cat_dir / "test"
        test_good_dir = test_dir / "good"
        gt_dir = cat_dir / "ground_truth"

        missing_required = False
        for req_name, req_path in (
            ("train/good", train_good_dir),
            ("test", test_dir),
            ("test/good", test_good_dir),
            ("ground_truth", gt_dir),
        ):
            if not req_path.is_dir():
                errors.append(
                    f"[Missing folder] {category}/{req_name} not found at {req_path}"
                )
                missing_required = True
        if missing_required:
            continue

        # --- 1. Inspect train/good ---
        train_files = _list_image_files(train_good_dir)
        if not train_files:
            errors.append(f"[Empty folder] No images found in {category}/train/good")
        _index_by_stem(train_files, f"{category}/train/good", errors)

        resolutions: Counter[str] = Counter()
        color_modes: Counter[str] = Counter()
        image_extensions: Counter[str] = Counter()
        mask_extensions: Counter[str] = Counter()
        mask_modes: Counter[str] = Counter()

        for img_path in train_files:
            ext = img_path.suffix.lower()
            image_extensions[ext] += 1
            global_image_extensions[ext] += 1
            try:
                (h, w), mode = _verify_and_decode_image(img_path)
                resolutions[f"{h}x{w}"] += 1
                color_modes[mode] += 1
            except Exception as exc:  # noqa: BLE001
                errors.append(f"[Corrupted image] {img_path}: {exc}")

        # --- 2. Inspect test/good ---
        test_good_files = _list_image_files(test_good_dir)
        if not test_good_files:
            errors.append(f"[Empty folder] No images found in {category}/test/good")
        _index_by_stem(test_good_files, f"{category}/test/good", errors)

        for img_path in test_good_files:
            ext = img_path.suffix.lower()
            image_extensions[ext] += 1
            global_image_extensions[ext] += 1
            try:
                (h, w), mode = _verify_and_decode_image(img_path)
                resolutions[f"{h}x{w}"] += 1
                color_modes[mode] += 1
            except Exception as exc:  # noqa: BLE001
                errors.append(f"[Corrupted image] {img_path}: {exc}")

        # --- 3. Inspect test/<defect_type> <-> ground_truth/<defect_type> ---
        test_defect_dirs = sorted(
            d.name for d in test_dir.iterdir() if d.is_dir() and d.name != "good"
        )
        gt_defect_dirs = sorted(d.name for d in gt_dir.iterdir() if d.is_dir())

        if not test_defect_dirs:
            errors.append(f"[Missing defects] No defect folders found in {category}/test/")

        # Check bidirectional defect folder parity
        test_defect_set = set(test_defect_dirs)
        gt_defect_set = set(gt_defect_dirs)
        for missing_gt_defect in sorted(test_defect_set - gt_defect_set):
            errors.append(
                f"[Missing ground_truth folder] {category}/ground_truth/{missing_gt_defect} "
                f"is missing for test/{missing_gt_defect}"
            )
        for orphan_gt_defect in sorted(gt_defect_set - test_defect_set):
            errors.append(
                f"[Orphan ground_truth folder] {category}/ground_truth/{orphan_gt_defect} "
                f"has no matching folder in {category}/test/"
            )

        defect_counts: dict[str, dict[str, int]] = {}
        cat_test_anomalous = 0
        cat_gt_masks = 0

        for defect_type in test_defect_dirs:
            defect_test_dir = test_dir / defect_type
            defect_gt_dir = gt_dir / defect_type

            defect_images = _list_image_files(defect_test_dir)
            if not defect_images:
                errors.append(
                    f"[Empty defect folder] No images in {category}/test/{defect_type}"
                )
            image_stem_map = _index_by_stem(
                defect_images, f"{category}/test/{defect_type}", errors
            )

            mask_stem_map: dict[str, Path] = {}
            defect_masks: list[Path] = []
            if defect_gt_dir.is_dir():
                defect_masks = _list_image_files(defect_gt_dir)
                mask_stem_map = _index_by_stem(
                    defect_masks,
                    f"{category}/ground_truth/{defect_type}",
                    errors,
                    strip_mask_suffix=True,
                )

            # Forward check: missing masks
            for stem in sorted(set(image_stem_map) - set(mask_stem_map)):
                errors.append(
                    f"[Missing mask] {category}/test/{defect_type}/{image_stem_map[stem].name} "
                    f"has no matching '{stem}_mask.*' in ground_truth/{defect_type}/"
                )

            # Reverse check: orphan masks
            for stem in sorted(set(mask_stem_map) - set(image_stem_map)):
                errors.append(
                    f"[Orphan mask] {category}/ground_truth/{defect_type}/{mask_stem_map[stem].name} "
                    f"has no matching test image in test/{defect_type}/"
                )

            # Verify & decode all defect images and matching masks + check native dimensions
            image_sizes: dict[str, tuple[int, int]] = {}
            for stem, img_path in sorted(image_stem_map.items()):
                ext = img_path.suffix.lower()
                image_extensions[ext] += 1
                global_image_extensions[ext] += 1
                try:
                    (h, w), mode = _verify_and_decode_image(img_path)
                    image_sizes[stem] = (h, w)
                    resolutions[f"{h}x{w}"] += 1
                    color_modes[mode] += 1
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"[Corrupted image] {img_path}: {exc}")

            for stem, mask_path in sorted(mask_stem_map.items()):
                ext = mask_path.suffix.lower()
                mask_extensions[ext] += 1
                global_mask_extensions[ext] += 1
                try:
                    (mh, mw), mmode = _verify_and_decode_image(mask_path)
                    mask_modes[mmode] += 1
                    if stem in image_sizes and image_sizes[stem] != (mh, mw):
                        ih, iw = image_sizes[stem]
                        errors.append(
                            f"[Dimension mismatch] {category}/{defect_type}/{stem}: "
                            f"image is {ih}x{iw} but mask is {mh}x{mw}"
                        )
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"[Corrupted mask] {mask_path}: {exc}")

            defect_counts[defect_type] = {
                "images": len(defect_images),
                "masks": len(defect_masks),
            }
            cat_test_anomalous += len(defect_images)
            cat_gt_masks += len(defect_masks)

        cat_train_good = len(train_files)
        cat_test_good = len(test_good_files)
        cat_test_total = cat_test_good + cat_test_anomalous

        categories_stats[category] = {
            "train_good": cat_train_good,
            "test_good": cat_test_good,
            "test_anomalous": cat_test_anomalous,
            "test_total": cat_test_total,
            "ground_truth_masks": cat_gt_masks,
            "num_defect_types": len(test_defect_dirs),
            "defect_types": defect_counts,
            "resolutions_hxw": dict(sorted(resolutions.items())),
            "image_color_modes": dict(sorted(color_modes.items())),
            "mask_color_modes": dict(sorted(mask_modes.items())),
            "image_extensions": dict(sorted(image_extensions.items())),
            "mask_extensions": dict(sorted(mask_extensions.items())),
        }

        totals["categories"] += 1
        totals["train_good"] += cat_train_good
        totals["test_good"] += cat_test_good
        totals["test_anomalous"] += cat_test_anomalous
        totals["test_total"] += cat_test_total
        totals["ground_truth_masks"] += cat_gt_masks
        totals["total_images"] += cat_train_good + cat_test_total
        totals["defect_types_total"] += len(test_defect_dirs)

    stats = {
        "dataset": "MVTec Anomaly Detection (MVTec AD)",
        "verified_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "expected_categories": list(MVTEC_CATEGORIES),
        "status": "PASSED" if not errors else "FAILED",
        "error_count": len(errors),
        "totals": totals,
        "global_image_extensions": dict(sorted(global_image_extensions.items())),
        "global_mask_extensions": dict(sorted(global_mask_extensions.items())),
        "categories": categories_stats,
    }
    return stats, errors


def render_markdown_summary(stats: dict[str, Any]) -> str:
    """Render a human-readable Markdown dataset summary report."""
    totals = stats["totals"]
    lines: list[str] = [
        "# MVTec AD Dataset Verification & Statistics Summary",
        "",
        f"- **Verification Status**: `{stats['status']}` (`{stats['error_count']}` critical errors)",
        f"- **Verified At (UTC)**: `{stats['verified_at_utc']}`",
        f"- **Categories Verified**: `{totals['categories']} / {len(MVTEC_CATEGORIES)}`",
        f"- **Total Images**: `{totals['total_images']}` (`{totals['train_good']}` train/good + `{totals['test_good']}` test/good + `{totals['test_anomalous']}` test/anomalous)",
        f"- **Total Ground-Truth Masks**: `{totals['ground_truth_masks']}` (1:1 matched with anomalous test images)",
        f"- **Discovered Image Extensions**: `{', '.join(f'{k} ({v})' for k, v in stats['global_image_extensions'].items())}`",
        f"- **Discovered Mask Extensions**: `{', '.join(f'{k} ({v})' for k, v in stats['global_mask_extensions'].items())}`",
        "",
        "> **Color Mode Note**: Grayscale (`L`) categories (`grid`, `screw`, `zipper`) are automatically converted to 3-channel RGB inside `MVTecDataset` so all models receive uniform `(3, H, W)` tensors.",
        "",
        "## Per-Category Summary",
        "",
        "| Category | Train (Good) | Test (Good) | Test (Anomalous) | Test Total | GT Masks | Defect Types | Native Resolution (H×W) | Color Mode(s) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- |",
    ]

    for category in MVTEC_CATEGORIES:
        info = stats["categories"].get(category)
        if not info:
            continue
        res_str = ", ".join(info["resolutions_hxw"].keys())
        mode_str = ", ".join(info["image_color_modes"].keys())
        lines.append(
            f"| `{category}` | {info['train_good']} | {info['test_good']} | "
            f"{info['test_anomalous']} | {info['test_total']} | {info['ground_truth_masks']} | "
            f"{info['num_defect_types']} | {res_str} | {mode_str} |"
        )

    lines.append(
        f"| **Total** | **{totals['train_good']}** | **{totals['test_good']}** | "
        f"**{totals['test_anomalous']}** | **{totals['test_total']}** | **{totals['ground_truth_masks']}** | "
        f"**{totals['defect_types_total']}** | — | — |"
    )

    lines.extend(["", "## Defect Breakdown by Category", ""])
    for category in MVTEC_CATEGORIES:
        info = stats["categories"].get(category)
        if not info:
            continue
        defect_parts = [
            f"`{defect}` ({counts['images']} imgs / {counts['masks']} masks)"
            for defect, counts in info["defect_types"].items()
        ]
        lines.append(f"- **`{category}`**: " + ", ".join(defect_parts))

    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify MVTec AD dataset integrity across all 15 categories."
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path(os.environ.get("MVTEC_ROOT", "mvtec_anomaly_detection")),
        help="Path to the local MVTec AD root directory (default: $MVTEC_ROOT or ./mvtec_anomaly_detection).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("docs"),
        help="Directory where dataset_stats.json and dataset_summary.md are written (default: ./docs).",
    )
    parser.add_argument(
        "--no-write-docs",
        action="store_true",
        help="Skip writing docs/dataset_stats.json and docs/dataset_summary.md.",
    )
    args = parser.parse_args(argv)

    print(f"Verifying MVTec AD dataset at: {args.dataset_root.resolve()}")
    stats, errors = verify_mvtec_dataset(args.dataset_root)

    if errors:
        print(f"\nFAILED: Found {len(errors)} critical dataset integrity error(s):", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    totals = stats["totals"]
    print(
        f"\nPASSED: Verified all {totals['categories']} categories | "
        f"train/good={totals['train_good']} | test/good={totals['test_good']} | "
        f"test/anomalous={totals['test_anomalous']} | gt_masks={totals['ground_truth_masks']} | "
        f"total_images={totals['total_images']}."
    )

    if not args.no_write_docs:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        json_path = args.output_dir / "dataset_stats.json"
        md_path = args.output_dir / "dataset_summary.md"
        json_path.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
        md_path.write_text(render_markdown_summary(stats), encoding="utf-8")
        print(f"Wrote statistics to: {json_path} and {md_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
