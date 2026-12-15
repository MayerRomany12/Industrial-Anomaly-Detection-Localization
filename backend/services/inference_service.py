"""Inference orchestration for single, multi-model compare, batch QA, and demo samples."""

from __future__ import annotations

import io
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from backend.config import BackendSettings
from backend.schemas import (
    BatchItemResult,
    BatchPresetId,
    BatchPresetInfo,
    BatchPresetsResponse,
    BatchResponse,
    ColormapName,
    CompareModelResult,
    CompareResponse,
    GroundTruthResult,
    PredictionResponse,
    SampleItem,
    SamplesResponse,
)
from backend.services.model_registry import (
    MODEL_ORDER,
    MODEL_SPECS,
    ArtifactNotFoundError,
    ModelRegistry,
)
from backend.services.visualization import (
    SUPPORTED_COLORMAPS,
    evaluate_ground_truth,
    make_thumbnail_data_uri,
    render_prediction_visuals,
)

IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"})


class InvalidImageError(ValueError):
    """Raised when uploaded file bytes are empty, oversized, or not a valid image."""


class SampleNotFoundError(FileNotFoundError):
    """Raised when a requested MVTec demo sample cannot be found or is invalid."""


def decode_image_bytes(raw_bytes: bytes, filename: str, max_bytes: int) -> Image.Image:
    """Strictly decode uploaded bytes into an RGB `PIL.Image.Image`."""
    if not raw_bytes:
        raise InvalidImageError(f"Uploaded file '{filename}' is empty.")
    if len(raw_bytes) > max_bytes:
        limit_mb = max_bytes / (1024 * 1024)
        raise InvalidImageError(
            f"Uploaded file '{filename}' exceeds the {limit_mb:.1f} MB limit."
        )
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img.load()
            rgb = img.convert("RGB")
            return rgb
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise InvalidImageError(
            f"File '{filename}' is not a valid readable image ({exc})."
        ) from exc


def validate_colormap(colormap: str) -> ColormapName:
    key = colormap.strip().lower()
    if key not in SUPPORTED_COLORMAPS:
        raise ValueError(
            f"Unsupported colormap '{colormap}'. Choose one of: {', '.join(SUPPORTED_COLORMAPS)}."
        )
    return key  # type: ignore[return-value]


class InferenceService:
    """High-level inference service consumed by FastAPI endpoints."""

    def __init__(self, settings: BackendSettings, registry: ModelRegistry) -> None:
        self.settings = settings
        self.registry = registry

    def _find_gt_mask(self, category: str, defect_type: str, image_path: Path) -> Path | None:
        if defect_type == "good":
            return None
        gt_dir = self.settings.mvtec_root / category / "ground_truth" / defect_type
        if not gt_dir.is_dir():
            return None
        expected_stem = f"{image_path.stem}_mask"
        for candidate in gt_dir.iterdir():
            if candidate.is_file() and candidate.stem == expected_stem:
                return candidate
        return None

    def _run_detector_on_pil(
        self,
        pil_rgb: Image.Image,
        model_name: str,
        category: str,
        filename: str,
        colormap: ColormapName = "turbo",
        overlay_alpha: float = 0.48,
        draw_boxes: bool = True,
        gt_info: tuple[str, Path | None] | None = None,
    ) -> PredictionResponse:
        spec = self.registry.validate_model_name(model_name)
        cat = self.registry.validate_category(category)
        cmap = validate_colormap(colormap)

        detector = self.registry.get_detector(spec.name, cat)
        result = detector.predict(pil_rgb)

        orig_w, orig_h = pil_rgb.size
        comparison_op = getattr(detector.config.thresholds, "comparison_op", ">")

        (
            original_png,
            heatmap_png,
            overlay_png,
            defect_area_percent,
            bounding_boxes,
            binary_mask,
        ) = render_prediction_visuals(
            original_rgb=pil_rgb,
            anomaly_map=result.anomaly_map,
            pixel_threshold=result.pixel_threshold,
            comparison_op=comparison_op,
            status=result.status,
            colormap=cmap,
            overlay_alpha=overlay_alpha,
            draw_boxes=draw_boxes,
        )

        score_ratio: float | None = None
        if result.image_threshold is not None and abs(result.image_threshold) > 1e-12:
            score_ratio = round(float(result.anomaly_score) / float(result.image_threshold), 4)

        gt_result: GroundTruthResult | None = None
        if gt_info is not None:
            defect_type, gt_mask_path = gt_info
            gt_result = evaluate_ground_truth(
                original_rgb=pil_rgb,
                pred_status=result.status,
                pred_binary_mask=binary_mask,
                defect_type=defect_type,
                gt_mask_path=gt_mask_path,
            )

        return PredictionResponse(
            model_name=spec.name,
            model_display_name=spec.display_name,
            category=cat,
            filename=filename,
            status=result.status,
            anomaly_score=round(float(result.anomaly_score), 6),
            image_threshold=(
                round(float(result.image_threshold), 6)
                if result.image_threshold is not None
                else None
            ),
            pixel_threshold=(
                round(float(result.pixel_threshold), 6)
                if result.pixel_threshold is not None
                else None
            ),
            score_ratio=score_ratio,
            inference_time_ms=round(float(result.inference_time_ms), 2),
            original_size=[orig_h, orig_w],
            anomaly_map_size=[int(result.anomaly_map_size[0]), int(result.anomaly_map_size[1])],
            colormap=cmap,
            overlay_alpha=round(float(overlay_alpha), 3),
            defect_area_percent=defect_area_percent,
            bounding_boxes=bounding_boxes,
            original_png=original_png,
            heatmap_png=heatmap_png,
            overlay_png=overlay_png,
            ground_truth=gt_result,
        )

    def predict_single(
        self,
        raw_bytes: bytes,
        filename: str,
        model_name: str,
        category: str,
        colormap: str = "turbo",
        overlay_alpha: float = 0.48,
        draw_boxes: bool = True,
    ) -> PredictionResponse:
        # Validate model/category/colormap upfront before decoding/running
        spec = self.registry.validate_model_name(model_name)
        cat = self.registry.validate_category(category)
        cmap = validate_colormap(colormap)
        pil_rgb = decode_image_bytes(raw_bytes, filename, self.settings.max_upload_bytes)
        return self._run_detector_on_pil(
            pil_rgb=pil_rgb,
            model_name=spec.name,
            category=cat,
            filename=filename,
            colormap=cmap,
            overlay_alpha=overlay_alpha,
            draw_boxes=draw_boxes,
        )

    def compare_models(
        self,
        raw_bytes: bytes,
        filename: str,
        category: str,
        model_names: list[str] | None = None,
        colormap: str = "turbo",
        overlay_alpha: float = 0.48,
        draw_boxes: bool = True,
    ) -> CompareResponse:
        cat = self.registry.validate_category(category)
        cmap = validate_colormap(colormap)
        selected = model_names if model_names else list(MODEL_ORDER)

        # Validate all requested model names first
        specs = [self.registry.validate_model_name(m) for m in selected]
        pil_rgb = decode_image_bytes(raw_bytes, filename, self.settings.max_upload_bytes)
        orig_w, orig_h = pil_rgb.size

        results: list[CompareModelResult] = []
        for spec in specs:
            if not self.registry.is_artifact_available(spec.name, cat):
                art_dir = self.registry.artifact_dir_for(spec.name, cat)
                results.append(
                    CompareModelResult(
                        model_name=spec.name,
                        model_display_name=spec.display_name,
                        scope=spec.scope,
                        available=False,
                        error=f"Artifacts not found in '{art_dir}'.",
                        prediction=None,
                    )
                )
                continue

            try:
                pred = self._run_detector_on_pil(
                    pil_rgb=pil_rgb,
                    model_name=spec.name,
                    category=cat,
                    filename=filename,
                    colormap=cmap,
                    overlay_alpha=overlay_alpha,
                    draw_boxes=draw_boxes,
                )
                results.append(
                    CompareModelResult(
                        model_name=spec.name,
                        model_display_name=spec.display_name,
                        scope=spec.scope,
                        available=True,
                        error=None,
                        prediction=pred,
                    )
                )
            except Exception as exc:  # pragma: no cover - defensive runtime isolation
                results.append(
                    CompareModelResult(
                        model_name=spec.name,
                        model_display_name=spec.display_name,
                        scope=spec.scope,
                        available=True,
                        error=str(exc),
                        prediction=None,
                    )
                )

        return CompareResponse(
            category=cat,
            filename=filename,
            original_size=[orig_h, orig_w],
            results=results,
        )

    def predict_batch(
        self,
        files: list[tuple[str, bytes]],
        model_name: str,
        category: str,
        colormap: str = "turbo",
        overlay_alpha: float = 0.48,
        draw_boxes: bool = True,
    ) -> BatchResponse:
        spec = self.registry.validate_model_name(model_name)
        cat = self.registry.validate_category(category)
        cmap = validate_colormap(colormap)

        if not files:
            raise InvalidImageError("At least one image file is required for batch inspection.")
        if len(files) > self.settings.max_batch_files:
            raise InvalidImageError(
                f"Batch limit is {self.settings.max_batch_files} images per request (got {len(files)})."
            )

        # Fail fast with 503 if artifacts are missing for the selected (model, category)
        _ = self.registry.get_detector(spec.name, cat)

        items: list[BatchItemResult] = []
        passed = 0
        rejected = 0
        failed = 0
        total_ms = 0.0

        for idx, (fname, raw_bytes) in enumerate(files):
            try:
                pil_rgb = decode_image_bytes(raw_bytes, fname, self.settings.max_upload_bytes)
                pred = self._run_detector_on_pil(
                    pil_rgb=pil_rgb,
                    model_name=spec.name,
                    category=cat,
                    filename=fname,
                    colormap=cmap,
                    overlay_alpha=overlay_alpha,
                    draw_boxes=draw_boxes,
                )
                if pred.status == "Normal":
                    passed += 1
                else:
                    rejected += 1
                total_ms += pred.inference_time_ms
                items.append(
                    BatchItemResult(
                        index=idx,
                        filename=fname,
                        status=pred.status,
                        anomaly_score=pred.anomaly_score,
                        image_threshold=pred.image_threshold,
                        score_ratio=pred.score_ratio,
                        defect_area_percent=pred.defect_area_percent,
                        inference_time_ms=pred.inference_time_ms,
                        num_defect_regions=len(pred.bounding_boxes),
                        error=None,
                        prediction=pred,
                    )
                )
            except InvalidImageError as exc:
                failed += 1
                items.append(
                    BatchItemResult(
                        index=idx,
                        filename=fname,
                        error=str(exc),
                    )
                )

        valid_count = passed + rejected
        pass_rate = round((passed / float(valid_count)) * 100.0, 2) if valid_count > 0 else 0.0

        return BatchResponse(
            model_name=spec.name,
            model_display_name=spec.display_name,
            category=cat,
            total=len(files),
            passed=passed,
            rejected=rejected,
            failed=failed,
            pass_rate_percent=pass_rate,
            total_inference_time_ms=round(total_ms, 2),
            items=items,
        )

    def list_samples(self, category: str, max_per_defect: int = 2) -> SamplesResponse:
        cat = self.registry.validate_category(category)
        test_root = self.settings.mvtec_root / cat / "test"
        if not test_root.is_dir():
            return SamplesResponse(category=cat, mvtec_available=False, samples=[])

        samples: list[SampleItem] = []
        subfolders = sorted([p for p in test_root.iterdir() if p.is_dir()], key=lambda p: (p.name != "good", p.name))

        for defect_dir in subfolders:
            defect_type = defect_dir.name
            is_anom = defect_type != "good"
            limit = 3 if not is_anom else max_per_defect
            img_files = sorted(
                [p for p in defect_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
            )[:limit]

            for img_path in img_files:
                sample_id = f"{cat}/{defect_type}/{img_path.name}"
                gt_mask = self._find_gt_mask(cat, defect_type, img_path)
                samples.append(
                    SampleItem(
                        sample_id=sample_id,
                        category=cat,
                        defect_type=defect_type,
                        is_anomalous=is_anom,
                        filename=img_path.name,
                        has_gt_mask=gt_mask is not None,
                        thumbnail_png=make_thumbnail_data_uri(img_path, max_side=128),
                    )
                )

        return SamplesResponse(category=cat, mvtec_available=True, samples=samples)

    def _resolve_sample_path(self, sample_id: str) -> tuple[str, str, Path]:
        parts = [p for p in sample_id.strip().replace("\\", "/").split("/") if p]
        if len(parts) != 3 or any(p in (".", "..") for p in parts):
            raise SampleNotFoundError(f"Invalid sample_id '{sample_id}'.")

        cat = self.registry.validate_category(parts[0])
        defect_type, fname = parts[1], parts[2]
        mvtec_root_resolved = self.settings.mvtec_root.resolve()
        candidate = (mvtec_root_resolved / cat / "test" / defect_type / fname).resolve()

        try:
            candidate.relative_to(mvtec_root_resolved)
        except ValueError as exc:
            raise SampleNotFoundError(f"Sample path escapes MVTec root: '{sample_id}'.") from exc

        if not candidate.is_file():
            raise SampleNotFoundError(f"Demo sample not found on disk: '{sample_id}'.")
        return cat, defect_type, candidate

    def predict_sample(
        self,
        sample_id: str,
        model_name: str,
        colormap: str = "turbo",
        overlay_alpha: float = 0.48,
        draw_boxes: bool = True,
        include_ground_truth: bool = True,
    ) -> PredictionResponse:
        spec = self.registry.validate_model_name(model_name)
        cmap = validate_colormap(colormap)
        cat, defect_type, img_path = self._resolve_sample_path(sample_id)

        with Image.open(img_path) as raw:
            raw.load()
            pil_rgb = raw.convert("RGB")

        gt_info: tuple[str, Path | None] | None = None
        if include_ground_truth:
            gt_mask = self._find_gt_mask(cat, defect_type, img_path)
            gt_info = (defect_type, gt_mask)

        return self._run_detector_on_pil(
            pil_rgb=pil_rgb,
            model_name=spec.name,
            category=cat,
            filename=f"{defect_type}/{img_path.name}",
            colormap=cmap,
            overlay_alpha=overlay_alpha,
            draw_boxes=draw_boxes,
            gt_info=gt_info,
        )

    def compare_sample(
        self,
        sample_id: str,
        model_names: list[str] | None = None,
        colormap: str = "turbo",
        overlay_alpha: float = 0.48,
        draw_boxes: bool = True,
        include_ground_truth: bool = True,
    ) -> CompareResponse:
        cmap = validate_colormap(colormap)
        cat, defect_type, img_path = self._resolve_sample_path(sample_id)
        selected = model_names if model_names else list(MODEL_ORDER)
        specs = [self.registry.validate_model_name(m) for m in selected]

        with Image.open(img_path) as raw:
            raw.load()
            pil_rgb = raw.convert("RGB")
        orig_w, orig_h = pil_rgb.size

        gt_info: tuple[str, Path | None] | None = None
        if include_ground_truth:
            gt_mask = self._find_gt_mask(cat, defect_type, img_path)
            gt_info = (defect_type, gt_mask)

        results: list[CompareModelResult] = []
        for spec in specs:
            if not self.registry.is_artifact_available(spec.name, cat):
                art_dir = self.registry.artifact_dir_for(spec.name, cat)
                results.append(
                    CompareModelResult(
                        model_name=spec.name,
                        model_display_name=spec.display_name,
                        scope=spec.scope,
                        available=False,
                        error=f"Artifacts not found in '{art_dir}'.",
                        prediction=None,
                    )
                )
                continue
            try:
                pred = self._run_detector_on_pil(
                    pil_rgb=pil_rgb,
                    model_name=spec.name,
                    category=cat,
                    filename=f"{defect_type}/{img_path.name}",
                    colormap=cmap,
                    overlay_alpha=overlay_alpha,
                    draw_boxes=draw_boxes,
                    gt_info=gt_info,
                )
                results.append(
                    CompareModelResult(
                        model_name=spec.name,
                        model_display_name=spec.display_name,
                        scope=spec.scope,
                        available=True,
                        error=None,
                        prediction=pred,
                    )
                )
            except ArtifactNotFoundError as exc:
                results.append(
                    CompareModelResult(
                        model_name=spec.name,
                        model_display_name=spec.display_name,
                        scope=spec.scope,
                        available=False,
                        error=str(exc),
                        prediction=None,
                    )
                )

        return CompareResponse(
            category=cat,
            filename=f"{defect_type}/{img_path.name}",
            original_size=[orig_h, orig_w],
            results=results,
        )

    def _collect_preset_files(
        self, category: str
    ) -> dict[BatchPresetId, tuple[str, str, list[tuple[str, Path]], int, int]]:
        """Build deterministic unseen official `test/` batches for a category."""
        cat = self.registry.validate_category(category)
        test_root = self.settings.mvtec_root / cat / "test"
        if not test_root.is_dir():
            return {}

        good_dir = test_root / "good"
        good_files: list[tuple[str, Path]] = []
        if good_dir.is_dir():
            good_files = [
                ("good", p)
                for p in sorted(good_dir.iterdir())
                if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
            ]

        defect_dirs = sorted(
            [p for p in test_root.iterdir() if p.is_dir() and p.name != "good"],
            key=lambda p: p.name,
        )
        buckets: list[list[tuple[str, Path]]] = []
        for d_dir in defect_dirs:
            d_files = [
                (d_dir.name, p)
                for p in sorted(d_dir.iterdir())
                if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
            ]
            if d_files:
                buckets.append(d_files)

        # Round-robin interleave across defect types for maximum diversity
        interleaved_defects: list[tuple[str, Path]] = []
        max_len = max((len(b) for b in buckets), default=0)
        for idx in range(max_len):
            for b in buckets:
                if idx < len(b):
                    interleaved_defects.append(b[idx])

        specs: list[tuple[BatchPresetId, str, str, int, int]] = [
            (
                "balanced_shift",
                "Balanced Production Shift",
                "Realistic 50/50 mix of normal parts and diverse unseen defect types.",
                4,
                4,
            ),
            (
                "defect_stress",
                "Multi-Defect Stress Batch",
                "High-defect batch sampling every defect type to verify recall & localization.",
                2,
                8,
            ),
            (
                "clean_line",
                "High-Yield Clean Line",
                "Mostly normal parts with occasional defects to verify low false-reject rate.",
                6,
                2,
            ),
        ]

        presets: dict[BatchPresetId, tuple[str, str, list[tuple[str, Path]], int, int]] = {}
        for pid, title, desc, n_good, n_anom in specs:
            chosen_good = good_files[:n_good]
            chosen_anom = interleaved_defects[:n_anom]
            combined = chosen_good + chosen_anom
            if combined:
                presets[pid] = (title, desc, combined, len(chosen_good), len(chosen_anom))
        return presets

    def list_batch_presets(self, category: str) -> BatchPresetsResponse:
        cat = self.registry.validate_category(category)
        presets_map = self._collect_preset_files(cat)
        if not presets_map:
            return BatchPresetsResponse(category=cat, mvtec_available=False, presets=[])

        infos: list[BatchPresetInfo] = []
        for pid, (title, desc, items, n_good, n_anom) in presets_map.items():
            # Pick up to 4 preview thumbnails (2 normal + 2 defective when possible)
            preview_paths = [p for _, p in items[:2]] + [p for _, p in items[-2:]]
            seen: set[Path] = set()
            thumbs: list[str] = []
            for p in preview_paths:
                if p not in seen and len(thumbs) < 4:
                    seen.add(p)
                    thumbs.append(make_thumbnail_data_uri(p, max_side=96))
            infos.append(
                BatchPresetInfo(
                    preset_id=pid,
                    title=title,
                    description=desc,
                    total_count=len(items),
                    normal_count=n_good,
                    anomalous_count=n_anom,
                    thumbnails=thumbs,
                )
            )
        return BatchPresetsResponse(category=cat, mvtec_available=True, presets=infos)

    def predict_preset_batch(
        self,
        category: str,
        model_name: str,
        preset_id: BatchPresetId = "balanced_shift",
        colormap: str = "turbo",
        overlay_alpha: float = 0.48,
        draw_boxes: bool = True,
        include_ground_truth: bool = True,
    ) -> BatchResponse:
        spec = self.registry.validate_model_name(model_name)
        cat = self.registry.validate_category(category)
        cmap = validate_colormap(colormap)

        presets_map = self._collect_preset_files(cat)
        if not presets_map or preset_id not in presets_map:
            raise SampleNotFoundError(
                f"Preset test batch '{preset_id}' is not available for category '{cat}' "
                f"(check local MVTEC_ROOT)."
            )

        # Ensure checkpoint exists upfront (raises 503 if missing)
        _ = self.registry.get_detector(spec.name, cat)

        _, _, sample_files, _, _ = presets_map[preset_id]
        items: list[BatchItemResult] = []
        passed = 0
        rejected = 0
        total_ms = 0.0

        for idx, (defect_type, img_path) in enumerate(sample_files):
            with Image.open(img_path) as raw:
                raw.load()
                pil_rgb = raw.convert("RGB")

            gt_info: tuple[str, Path | None] | None = None
            if include_ground_truth:
                gt_info = (defect_type, self._find_gt_mask(cat, defect_type, img_path))

            fname = f"{defect_type}/{img_path.name}"
            pred = self._run_detector_on_pil(
                pil_rgb=pil_rgb,
                model_name=spec.name,
                category=cat,
                filename=fname,
                colormap=cmap,
                overlay_alpha=overlay_alpha,
                draw_boxes=draw_boxes,
                gt_info=gt_info,
            )
            if pred.status == "Normal":
                passed += 1
            else:
                rejected += 1
            total_ms += pred.inference_time_ms
            items.append(
                BatchItemResult(
                    index=idx,
                    filename=fname,
                    status=pred.status,
                    anomaly_score=pred.anomaly_score,
                    image_threshold=pred.image_threshold,
                    score_ratio=pred.score_ratio,
                    defect_area_percent=pred.defect_area_percent,
                    inference_time_ms=pred.inference_time_ms,
                    num_defect_regions=len(pred.bounding_boxes),
                    error=None,
                    prediction=pred,
                )
            )

        valid_count = passed + rejected
        pass_rate = round((passed / float(valid_count)) * 100.0, 2) if valid_count > 0 else 0.0

        return BatchResponse(
            model_name=spec.name,
            model_display_name=spec.display_name,
            category=cat,
            total=len(sample_files),
            passed=passed,
            rejected=rejected,
            failed=0,
            pass_rate_percent=pass_rate,
            total_inference_time_ms=round(total_ms, 2),
            items=items,
        )
