"""Service for serving Task 5 verified benchmark metrics, advisor cards, and static visuals."""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

from backend.config import BackendSettings
from backend.schemas import (
    AdvisorRecommendation,
    EvaluationAssetItem,
    EvaluationAssetsResponse,
    EvaluationSummaryResponse,
)
from backend.services.model_registry import MODEL_SPECS


def _parse_value(val: str) -> Any:
    text = val.strip()
    if text == "" or text.lower() in ("nan", "none", "null"):
        return None
    try:
        if "." not in text and "e" not in text.lower():
            return int(text)
    except ValueError:
        pass
    try:
        num = float(text)
        return None if (math.isnan(num) or math.isinf(num)) else num
    except ValueError:
        return text


def _read_csv_records(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            records.append({k: _parse_value(v) for k, v in row.items() if k is not None})
    return records


def _format_asset_label(filename: str) -> str:
    stem = Path(filename).stem
    # Strip numeric prefixes like "01_"
    parts = stem.split("_")
    if parts and parts[0].isdigit():
        parts = parts[1:]
    label = " ".join(parts).title()
    return (
        label.replace("Auroc", "AUROC")
        .replace("F1", "F1")
        .replace("Padim", "PaDiM")
        .replace("Patchcore", "PatchCore")
        .replace("Efficientad", "EfficientAD-M")
    )


class EvaluationService:
    """Reads Areej's Task 5 evaluation tables, charts, visuals, and summary report."""

    def __init__(self, settings: BackendSettings) -> None:
        self.settings = settings

    def is_available(self) -> bool:
        return (self.settings.eval_results_dir / "tables" / "macro_summary.csv").is_file()

    def _build_advisor_recommendations(
        self, macro_rows: list[dict[str, Any]]
    ) -> list[AdvisorRecommendation]:
        by_model = {str(r.get("model", "")).lower(): r for r in macro_rows}
        if not by_model:
            return []

        recs: list[AdvisorRecommendation] = []

        if "patchcore" in by_model:
            r = by_model["patchcore"]
            recs.append(
                AdvisorRecommendation(
                    use_case="Zero-Defect Quality Gate",
                    recommended_model="patchcore",
                    model_display_name=MODEL_SPECS["patchcore"].display_name,
                    scope="core",
                    highlight_metric=(
                        f"{float(r['image_auroc']) * 100:.1f}% Image AUROC · "
                        f"{float(r['image_f1']) * 100:.1f}% Image F1"
                    ),
                    rationale=(
                        "Best choice when missed defects are costly. Leads 10/15 categories in "
                        "Image AUROC and achieves 96.9% Image Recall with only 50 missed defects "
                        "across all 1,258 anomalous test parts."
                    ),
                )
            )

        if "efficientad" in by_model:
            r = by_model["efficientad"]
            recs.append(
                AdvisorRecommendation(
                    use_case="Balanced Production Line",
                    recommended_model="efficientad",
                    model_display_name=MODEL_SPECS["efficientad"].display_name,
                    scope="extension",
                    highlight_metric=(
                        f"{float(r['pixel_f1']) * 100:.1f}% Pixel F1 · "
                        f"{float(r['latency_internal_ms_mean']):.1f} ms internal"
                    ),
                    rationale=(
                        "Optimal accuracy-latency sweet spot: 6.7× faster internal inference than "
                        "PatchCore while delivering #1 Pixel F1 (44.9%) and 95.4% Image AUROC."
                    ),
                )
            )

        if "padim" in by_model:
            r = by_model["padim"]
            recs.append(
                AdvisorRecommendation(
                    use_case="High-Speed Conveyor Line",
                    recommended_model="padim",
                    model_display_name=MODEL_SPECS["padim"].display_name,
                    scope="core",
                    highlight_metric=(
                        f"{float(r['latency_internal_ms_mean']):.1f} ms internal · "
                        f"{float(r['pixel_auroc']) * 100:.1f}% Pixel AUROC"
                    ),
                    rationale=(
                        "Fastest end-to-end inference (54.5 ms wall / 6.9 ms GPU) with near-top "
                        "localization quality (96.6% Pixel AUROC), ideal for real-time conveyor belts."
                    ),
                )
            )

        if "autoencoder" in by_model:
            r = by_model["autoencoder"]
            recs.append(
                AdvisorRecommendation(
                    use_case="Ultra-Light Edge Footprint",
                    recommended_model="autoencoder",
                    model_display_name=MODEL_SPECS["autoencoder"].display_name,
                    scope="core",
                    highlight_metric=(
                        f"{float(r['gpu_mem_peak_mb']):.0f} MB VRAM · "
                        f"{float(r['artifact_size_mb']):.1f} MB / category"
                    ),
                    rationale=(
                        "Smallest memory and storage footprint (362 MB total for all 15 categories). "
                        "Useful as a fast, low-VRAM baseline when hardware is severely constrained."
                    ),
                )
            )

        return recs

    def get_summary(self) -> EvaluationSummaryResponse:
        tables_dir = self.settings.eval_results_dir / "tables"
        if not self.is_available():
            return EvaluationSummaryResponse(available=False)

        macro_summary = _read_csv_records(tables_dir / "macro_summary.csv")
        category_metrics = _read_csv_records(tables_dir / "category_metrics_all.csv")
        winners = _read_csv_records(tables_dir / "winners_per_category.csv")
        confusion_overall = _read_csv_records(tables_dir / "confusion_overall_pooled_counts.csv")
        confusion_per_category = _read_csv_records(tables_dir / "confusion_per_category.csv")

        # Enrich macro rows with display_name for cleaner frontend rendering
        for row in macro_summary:
            m = str(row.get("model", "")).lower()
            if m in MODEL_SPECS:
                row["display_name"] = MODEL_SPECS[m].display_name
                row["owner"] = MODEL_SPECS[m].owner

        summary_md = ""
        if self.settings.eval_summary_md.is_file():
            summary_md = self.settings.eval_summary_md.read_text(encoding="utf-8")
        elif (self.settings.eval_results_dir / "comparison_summary_auto.md").is_file():
            summary_md = (
                self.settings.eval_results_dir / "comparison_summary_auto.md"
            ).read_text(encoding="utf-8")

        return EvaluationSummaryResponse(
            available=True,
            macro_summary=macro_summary,
            category_metrics=category_metrics,
            winners=winners,
            confusion_overall=confusion_overall,
            confusion_per_category=confusion_per_category,
            advisor_recommendations=self._build_advisor_recommendations(macro_summary),
            summary_markdown=summary_md,
        )

    def get_assets(self) -> EvaluationAssetsResponse:
        charts_dir = self.settings.eval_results_dir / "charts"
        visuals_dir = self.settings.eval_results_dir / "visuals"
        if not charts_dir.is_dir() and not visuals_dir.is_dir():
            return EvaluationAssetsResponse(available=False)

        charts: list[EvaluationAssetItem] = []
        if charts_dir.is_dir():
            for path in sorted(charts_dir.iterdir()):
                if path.is_file() and path.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
                    charts.append(
                        EvaluationAssetItem(
                            name=path.name,
                            label=_format_asset_label(path.name),
                            url=f"/static/evaluation/charts/{path.name}",
                            kind="chart",
                        )
                    )

        visuals: list[EvaluationAssetItem] = []
        if visuals_dir.is_dir():
            for path in sorted(visuals_dir.iterdir()):
                if path.is_file() and path.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
                    visuals.append(
                        EvaluationAssetItem(
                            name=path.name,
                            label=_format_asset_label(path.name),
                            url=f"/static/evaluation/visuals/{path.name}",
                            kind="visual",
                        )
                    )

        return EvaluationAssetsResponse(
            available=len(charts) > 0 or len(visuals) > 0,
            charts=charts,
            visuals=visuals,
        )
