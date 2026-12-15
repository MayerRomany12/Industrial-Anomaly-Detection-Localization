"""Aligned heatmap, overlay, defect bounding-box, and ground-truth visualization utilities."""

from __future__ import annotations

import base64
import io
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from backend.schemas import BoundingBox, ColormapName, GroundTruthResult, PredictionStatus

SUPPORTED_COLORMAPS: tuple[ColormapName, ...] = ("turbo", "jet", "inferno", "magma")


def encode_pil_to_data_uri(image: Image.Image) -> str:
    """Encode a PIL image as a PNG data URI (`data:image/png;base64,...`)."""
    buf = io.BytesIO()
    image.save(buf, format="PNG", optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def make_thumbnail_data_uri(image_path: Path, max_side: int = 128) -> str:
    """Generate a compact square-ish JPEG/PNG thumbnail data URI for sample pickers."""
    with Image.open(image_path) as raw:
        img = raw.convert("RGB")
        img.thumbnail((max_side, max_side), Image.Resampling.BILINEAR)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=82, optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def normalize_anomaly_map_for_display(
    anomaly_map: np.ndarray,
    pixel_threshold: float | None = None,
) -> np.ndarray:
    """Map continuous anomaly scores to `[0, 1]` using threshold-anchored scaling.

    Anchoring `vmax` against `pixel_threshold` prevents benign noise on Normal images
    from being stretched to bright red while ensuring true defects stand out sharply.
    """
    amap = np.asarray(anomaly_map, dtype=np.float32)
    if amap.size == 0:
        return np.zeros_like(amap, dtype=np.float32)

    p5 = float(np.percentile(amap, 5.0))
    p995 = float(np.percentile(amap, 99.5))

    if pixel_threshold is not None and pixel_threshold > 0.0:
        vmin = min(p5, pixel_threshold * 0.25)
        vmax = max(p995, pixel_threshold * 1.45, vmin + 1e-6)
    else:
        vmin = float(np.min(amap))
        vmax = max(float(np.max(amap)), vmin + 1e-6)

    norm = (amap - vmin) / (vmax - vmin)
    return np.clip(norm, 0.0, 1.0).astype(np.float32)


def extract_defect_regions(
    anomaly_map: np.ndarray,
    pixel_threshold: float | None,
    comparison_op: str = ">",
    status: PredictionStatus = "Normal",
    max_boxes: int = 8,
) -> tuple[np.ndarray, float, list[BoundingBox]]:
    """Threshold `anomaly_map`, compute `defect_area_percent`, and extract defect bounding boxes."""
    amap = np.asarray(anomaly_map, dtype=np.float32)
    h, w = int(amap.shape[0]), int(amap.shape[1])
    total_px = max(1, h * w)

    if pixel_threshold is None:
        empty_mask = np.zeros((h, w), dtype=np.uint8)
        return empty_mask, 0.0, []

    if comparison_op == ">=":
        binary = (amap >= float(pixel_threshold)).astype(np.uint8)
    else:
        binary = (amap > float(pixel_threshold)).astype(np.uint8)

    defect_area_percent = round(float(binary.sum()) / float(total_px) * 100.0, 3)

    labeled, num_features = ndimage.label(binary)
    if num_features == 0:
        return binary, defect_area_percent, []

    # Filter stray 1-pixel specks unless the image is Anomaly and only tiny regions exist.
    min_area = max(12, int(total_px * 0.00015))
    slices = ndimage.find_objects(labeled)

    candidates: list[BoundingBox] = []
    fallback_candidates: list[BoundingBox] = []

    for label_id, slc in enumerate(slices, start=1):
        if slc is None:
            continue
        y_slice, x_slice = slc
        region_mask = labeled[y_slice, x_slice] == label_id
        area_px = int(region_mask.sum())
        if area_px <= 0:
            continue

        y0, y1 = int(y_slice.start), int(y_slice.stop)
        x0, x1 = int(x_slice.start), int(x_slice.stop)
        region_scores = amap[y_slice, x_slice][region_mask]
        max_score = float(np.max(region_scores)) if region_scores.size > 0 else 0.0

        box = BoundingBox(
            x=x0,
            y=y0,
            width=x1 - x0,
            height=y1 - y0,
            area_px=area_px,
            area_percent=round(area_px / float(total_px) * 100.0, 3),
            max_score=round(max_score, 5),
            x_norm=round(x0 / float(w), 5),
            y_norm=round(y0 / float(h), 5),
            w_norm=round((x1 - x0) / float(w), 5),
            h_norm=round((y1 - y0) / float(h), 5),
        )
        if area_px >= min_area:
            candidates.append(box)
        else:
            fallback_candidates.append(box)

    selected = candidates if candidates else (fallback_candidates if status == "Anomaly" else [])
    selected.sort(key=lambda b: (b.area_px, b.max_score), reverse=True)
    return binary, defect_area_percent, selected[:max_boxes]


def render_prediction_visuals(
    original_rgb: Image.Image,
    anomaly_map: np.ndarray,
    pixel_threshold: float | None = None,
    comparison_op: str = ">",
    status: PredictionStatus = "Normal",
    colormap: ColormapName = "turbo",
    overlay_alpha: float = 0.48,
    draw_boxes: bool = True,
) -> tuple[str, str, str, float, list[BoundingBox], np.ndarray]:
    """Render exact `original_size`-aligned original, heatmap, and overlay PNGs.

    Returns:
        `(original_png, heatmap_png, overlay_png, defect_area_percent, bounding_boxes, binary_mask)`
    """
    rgb = original_rgb.convert("RGB")
    orig_w, orig_h = rgb.size
    amap = np.asarray(anomaly_map, dtype=np.float32)

    if amap.shape != (orig_h, orig_w):
        raise ValueError(
            f"Aligned anomaly_map shape {amap.shape} does not match original image size "
            f"({orig_h}, {orig_w})."
        )

    cmap_name = colormap if colormap in SUPPORTED_COLORMAPS else "turbo"
    alpha = float(np.clip(overlay_alpha, 0.0, 1.0))

    norm_map = normalize_anomaly_map_for_display(amap, pixel_threshold=pixel_threshold)
    cmap = matplotlib.colormaps[cmap_name]
    heatmap_rgba = cmap(norm_map)  # (H, W, 4) float in [0, 1]
    heatmap_rgb_arr = np.clip(heatmap_rgba[:, :, :3] * 255.0, 0, 255).astype(np.uint8)
    heatmap_pil = Image.fromarray(heatmap_rgb_arr, mode="RGB")

    # Blend original RGB and heatmap RGB cleanly at exact original_size
    orig_arr = np.asarray(rgb, dtype=np.float32)
    heat_arr = heatmap_rgb_arr.astype(np.float32)
    blended_arr = np.clip((1.0 - alpha) * orig_arr + alpha * heat_arr, 0, 255).astype(np.uint8)
    overlay_pil = Image.fromarray(blended_arr, mode="RGB")

    binary_mask, defect_area_percent, bounding_boxes = extract_defect_regions(
        anomaly_map=amap,
        pixel_threshold=pixel_threshold,
        comparison_op=comparison_op,
        status=status,
    )

    if draw_boxes and bounding_boxes:
        draw = ImageDraw.Draw(overlay_pil)
        stroke = max(2, int(round(min(orig_w, orig_h) / 260.0)))
        for box in bounding_boxes:
            x0, y0 = box.x, box.y
            x1, y1 = min(orig_w - 1, box.x + box.width), min(orig_h - 1, box.y + box.height)
            # Crisp dark outer halo + bright red/coral inner box for legibility on any texture
            draw.rectangle([x0, y0, x1, y1], outline=(15, 23, 42), width=stroke + 2)
            draw.rectangle([x0, y0, x1, y1], outline=(239, 68, 68), width=stroke)

    original_png = encode_pil_to_data_uri(rgb)
    heatmap_png = encode_pil_to_data_uri(heatmap_pil)
    overlay_png = encode_pil_to_data_uri(overlay_pil)
    return (
        original_png,
        heatmap_png,
        overlay_png,
        defect_area_percent,
        bounding_boxes,
        binary_mask,
    )


def evaluate_ground_truth(
    original_rgb: Image.Image,
    pred_status: PredictionStatus,
    pred_binary_mask: np.ndarray,
    defect_type: str,
    gt_mask_path: Path | None,
) -> GroundTruthResult:
    """Compare prediction against an unseen official MVTec test ground-truth mask."""
    is_anomalous = defect_type != "good"
    true_status: PredictionStatus = "Anomaly" if is_anomalous else "Normal"
    prediction_correct = pred_status == true_status

    orig_w, orig_h = original_rgb.size
    if not is_anomalous or gt_mask_path is None or not gt_mask_path.is_file():
        return GroundTruthResult(
            true_status=true_status,
            defect_type=defect_type,
            prediction_correct=prediction_correct,
            has_gt_mask=False,
            gt_mask_png=None,
            pixel_iou=None,
            pixel_dice=None,
            gt_area_percent=0.0,
        )

    with Image.open(gt_mask_path) as raw_mask:
        gt_gray = raw_mask.convert("L")
        if gt_gray.size != (orig_w, orig_h):
            gt_gray = gt_gray.resize((orig_w, orig_h), Image.Resampling.NEAREST)
        gt_arr = (np.asarray(gt_gray, dtype=np.uint8) > 127).astype(np.uint8)

    pred_bin = (np.asarray(pred_binary_mask, dtype=np.uint8) > 0).astype(np.uint8)
    intersection = int(np.logical_and(gt_arr == 1, pred_bin == 1).sum())
    union = int(np.logical_or(gt_arr == 1, pred_bin == 1).sum())
    gt_sum = int(gt_arr.sum())
    pred_sum = int(pred_bin.sum())

    pixel_iou = round(intersection / float(union), 4) if union > 0 else 1.0
    pixel_dice = (
        round((2.0 * intersection) / float(gt_sum + pred_sum), 4)
        if (gt_sum + pred_sum) > 0
        else 1.0
    )
    gt_area_percent = round(gt_sum / float(max(1, orig_h * orig_w)) * 100.0, 3)

    # Render clean high-contrast Ground Truth overlay (original darkened slightly + emerald GT mask)
    orig_arr = np.asarray(original_rgb.convert("RGB"), dtype=np.float32) * 0.72
    gt_vis = orig_arr.copy()
    mask_bool = gt_arr == 1
    gt_vis[mask_bool, 0] = 0.25 * gt_vis[mask_bool, 0] + 0.75 * 16.0
    gt_vis[mask_bool, 1] = 0.25 * gt_vis[mask_bool, 1] + 0.75 * 185.0
    gt_vis[mask_bool, 2] = 0.25 * gt_vis[mask_bool, 2] + 0.75 * 129.0
    gt_pil = Image.fromarray(np.clip(gt_vis, 0, 255).astype(np.uint8), mode="RGB")

    return GroundTruthResult(
        true_status=true_status,
        defect_type=defect_type,
        prediction_correct=prediction_correct,
        has_gt_mask=True,
        gt_mask_png=encode_pil_to_data_uri(gt_pil),
        pixel_iou=pixel_iou,
        pixel_dice=pixel_dice,
        gt_area_percent=gt_area_percent,
    )
