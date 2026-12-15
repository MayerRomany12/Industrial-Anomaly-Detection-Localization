"""Pydantic v2 request and response schemas for the FastAPI backend."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

ColormapName = Literal["turbo", "jet", "inferno", "magma"]
PredictionStatus = Literal["Normal", "Anomaly"]


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    device: str
    cuda_available: bool
    gpu_name: str | None = None
    artifacts_root: str
    mvtec_available: bool
    evaluation_available: bool
    loaded_models_count: int
    available_models_count: int


class ModelInfo(BaseModel):
    name: str
    display_name: str
    scope: Literal["core", "extension"]
    owner: str
    tagline: str
    artifact_file: str
    available: bool
    available_categories: list[str] = Field(default_factory=list)
    missing_categories: list[str] = Field(default_factory=list)
    available_count: int = 0
    total_categories: int = 15


class ModelsResponse(BaseModel):
    models: list[ModelInfo]
    default_model: str


class CategoryInfo(BaseModel):
    name: str
    display_name: str
    group: Literal["object", "texture"]
    available_models: list[str] = Field(default_factory=list)
    has_demo_samples: bool = False


class CategoriesResponse(BaseModel):
    categories: list[CategoryInfo]


class BoundingBox(BaseModel):
    x: int
    y: int
    width: int
    height: int
    area_px: int
    area_percent: float
    max_score: float
    x_norm: float
    y_norm: float
    w_norm: float
    h_norm: float


class GroundTruthResult(BaseModel):
    true_status: PredictionStatus
    defect_type: str
    prediction_correct: bool
    has_gt_mask: bool
    gt_mask_png: str | None = None
    pixel_iou: float | None = None
    pixel_dice: float | None = None
    gt_area_percent: float = 0.0


class PredictionResponse(BaseModel):
    model_name: str
    model_display_name: str
    category: str
    filename: str
    status: PredictionStatus
    anomaly_score: float
    image_threshold: float | None = None
    pixel_threshold: float | None = None
    score_ratio: float | None = None
    inference_time_ms: float
    original_size: list[int] = Field(description="[height, width]")
    anomaly_map_size: list[int] = Field(description="[height, width]")
    colormap: ColormapName = "turbo"
    overlay_alpha: float = 0.48
    defect_area_percent: float = 0.0
    bounding_boxes: list[BoundingBox] = Field(default_factory=list)
    original_png: str
    heatmap_png: str
    overlay_png: str
    ground_truth: GroundTruthResult | None = None


class CompareModelResult(BaseModel):
    model_name: str
    model_display_name: str
    scope: Literal["core", "extension"]
    available: bool
    error: str | None = None
    prediction: PredictionResponse | None = None


class CompareResponse(BaseModel):
    category: str
    filename: str
    original_size: list[int]
    results: list[CompareModelResult]


class BatchItemResult(BaseModel):
    index: int
    filename: str
    status: PredictionStatus | None = None
    anomaly_score: float | None = None
    image_threshold: float | None = None
    score_ratio: float | None = None
    defect_area_percent: float | None = None
    inference_time_ms: float | None = None
    num_defect_regions: int = 0
    error: str | None = None
    prediction: PredictionResponse | None = None


class BatchResponse(BaseModel):
    model_name: str
    model_display_name: str
    category: str
    total: int
    passed: int
    rejected: int
    failed: int
    pass_rate_percent: float
    total_inference_time_ms: float
    items: list[BatchItemResult]


class SampleItem(BaseModel):
    sample_id: str
    category: str
    defect_type: str
    is_anomalous: bool
    filename: str
    has_gt_mask: bool
    thumbnail_png: str


class SamplesResponse(BaseModel):
    category: str
    mvtec_available: bool
    samples: list[SampleItem]


BatchPresetId = Literal["balanced_shift", "defect_stress", "clean_line"]


class BatchPresetInfo(BaseModel):
    preset_id: BatchPresetId
    title: str
    description: str
    total_count: int
    normal_count: int
    anomalous_count: int
    thumbnails: list[str] = Field(default_factory=list)


class BatchPresetsResponse(BaseModel):
    category: str
    mvtec_available: bool
    presets: list[BatchPresetInfo] = Field(default_factory=list)


class AdvisorRecommendation(BaseModel):
    use_case: str
    recommended_model: str
    model_display_name: str
    scope: Literal["core", "extension"]
    highlight_metric: str
    rationale: str


class EvaluationSummaryResponse(BaseModel):
    available: bool
    macro_summary: list[dict[str, Any]] = Field(default_factory=list)
    category_metrics: list[dict[str, Any]] = Field(default_factory=list)
    winners: list[dict[str, Any]] = Field(default_factory=list)
    confusion_overall: list[dict[str, Any]] = Field(default_factory=list)
    confusion_per_category: list[dict[str, Any]] = Field(default_factory=list)
    advisor_recommendations: list[AdvisorRecommendation] = Field(default_factory=list)
    summary_markdown: str = ""


class EvaluationAssetItem(BaseModel):
    name: str
    label: str
    url: str
    kind: Literal["chart", "visual"]


class EvaluationAssetsResponse(BaseModel):
    available: bool
    charts: list[EvaluationAssetItem] = Field(default_factory=list)
    visuals: list[EvaluationAssetItem] = Field(default_factory=list)
