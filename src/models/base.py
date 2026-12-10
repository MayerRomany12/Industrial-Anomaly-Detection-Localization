"""Shared prediction contract, preprocessing/threshold configs, and base model interface.

Designed for the three core models:
- Autoencoder (Galal)
- PaDiM (Sedeq)
- PatchCore (Menna)
And intentionally model-agnostic so optional extensions (e.g., EfficientAD) plug in
seamlessly with zero changes to the evaluation pipeline or FastAPI/Streamlit/React apps.

Core Directionality Rule:
    Higher `anomaly_score` and higher `anomaly_map` pixel values MUST always
    indicate a stronger anomaly.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np

from src.data.constants import DEFAULT_IMAGE_SIZE
from src.data.transforms import GeometricConfig, NormalizationPreset

PredictionStatus = Literal["Normal", "Anomaly"]
ComparisonOp = Literal[">", ">="]


@dataclass
class PredictionResult:
    """Standardized prediction output returned by all anomaly detection models.

    Attributes:
        model_name: Model identifier (e.g., `"autoencoder"`, `"padim"`, `"patchcore"`).
        category: MVTec AD category name (e.g., `"bottle"`).
        status: Predicted image-level class (`"Normal"` or `"Anomaly"`).
        anomaly_score: Scalar image-level anomaly score. Higher ALWAYS means stronger anomaly.
        anomaly_map: 2D continuous floating-point pixel-level anomaly map of shape `(H, W)`
            and dtype `np.float32`. Higher ALWAYS means stronger anomaly.
        anomaly_map_size: Explicit `(H, W)` dimensions of `anomaly_map`.
        inference_time_ms: Measured inference latency in milliseconds (`>= 0.0`).
        image_threshold: Operating image-level threshold used to derive `status` (optional).
        pixel_threshold: Optional pixel-level threshold for pixel Precision/Recall/F1
            (kept strictly distinct from `image_threshold`).
    """

    model_name: str
    category: str
    status: PredictionStatus
    anomaly_score: float
    anomaly_map: np.ndarray
    anomaly_map_size: tuple[int, int]
    inference_time_ms: float
    image_threshold: float | None = None
    pixel_threshold: float | None = None

    def __post_init__(self) -> None:
        if self.status not in ("Normal", "Anomaly"):
            raise ValueError(f"status must be 'Normal' or 'Anomaly', got {self.status!r}.")
        if self.inference_time_ms < 0:
            raise ValueError(
                f"inference_time_ms must be non-negative, got {self.inference_time_ms}."
            )

        arr = np.asarray(self.anomaly_map, dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError(
                f"anomaly_map must be a 2D (H, W) array, got shape {arr.shape}."
            )
        self.anomaly_map = arr

        expected_hw = (int(self.anomaly_map_size[0]), int(self.anomaly_map_size[1]))
        if expected_hw != (arr.shape[0], arr.shape[1]):
            raise ValueError(
                f"anomaly_map_size {expected_hw} does not match anomaly_map.shape {arr.shape}."
            )
        self.anomaly_map_size = expected_hw
        self.anomaly_score = float(self.anomaly_score)
        self.inference_time_ms = float(self.inference_time_ms)

    def to_summary_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable summary (excluding raw pixel array)."""
        return {
            "model_name": self.model_name,
            "category": self.category,
            "status": self.status,
            "anomaly_score": self.anomaly_score,
            "anomaly_map_size": list(self.anomaly_map_size),
            "inference_time_ms": self.inference_time_ms,
            "image_threshold": self.image_threshold,
            "pixel_threshold": self.pixel_threshold,
        }


@dataclass
class TransformSpec:
    """Declarative, JSON-serializable specification of a named transform step.

    Python callables are NEVER stored in JSON; instead, save the transform name
    and its JSON-serializable parameters so checkpoints can reconstruct identical
    preprocessing at reload time.
    """

    transform_name: str
    parameters: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "transform_name": self.transform_name,
            "parameters": dict(self.parameters),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TransformSpec":
        return cls(
            transform_name=str(data["transform_name"]),
            parameters=dict(data.get("parameters", {})),
        )


@dataclass
class PreprocessingConfig:
    """Complete preprocessing configuration persisted alongside a trained checkpoint.

    Guarantees that reloading a checkpoint reproduces exact train-time preprocessing
    during Evaluation (Areej) and Backend Inference (Mayer).
    """

    image_size: tuple[int, int] = DEFAULT_IMAGE_SIZE
    center_crop: tuple[int, int] | None = None
    normalization: NormalizationPreset = "imagenet"
    normalization_mean: tuple[float, float, float] | None = None
    normalization_std: tuple[float, float, float] | None = None
    image_transform_config: list[TransformSpec] = field(default_factory=list)
    model_specific_preprocessing: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        geom = GeometricConfig(image_size=self.image_size, center_crop=self.center_crop)
        self.image_size = geom.image_size  # type: ignore[assignment]
        self.center_crop = geom.center_crop  # type: ignore[assignment]

    @property
    def final_size(self) -> tuple[int, int]:
        return self.to_geometric_config().final_size

    def to_geometric_config(self) -> GeometricConfig:
        return GeometricConfig(image_size=self.image_size, center_crop=self.center_crop)

    def to_dict(self) -> dict[str, Any]:
        return {
            "image_size": list(self.image_size),
            "center_crop": list(self.center_crop) if self.center_crop is not None else None,
            "final_size": list(self.final_size),
            "normalization": self.normalization,
            "normalization_mean": (
                list(self.normalization_mean) if self.normalization_mean is not None else None
            ),
            "normalization_std": (
                list(self.normalization_std) if self.normalization_std is not None else None
            ),
            "image_transform_config": [spec.to_dict() for spec in self.image_transform_config],
            "model_specific_preprocessing": dict(self.model_specific_preprocessing),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PreprocessingConfig":
        img_size = tuple(int(v) for v in data["image_size"])
        crop_raw = data.get("center_crop")
        crop = tuple(int(v) for v in crop_raw) if crop_raw is not None else None
        mean_raw = data.get("normalization_mean")
        std_raw = data.get("normalization_std")
        return cls(
            image_size=(img_size[0], img_size[1]),
            center_crop=(crop[0], crop[1]) if crop is not None else None,
            normalization=data.get("normalization", "imagenet"),
            normalization_mean=(
                (float(mean_raw[0]), float(mean_raw[1]), float(mean_raw[2]))
                if mean_raw is not None
                else None
            ),
            normalization_std=(
                (float(std_raw[0]), float(std_raw[1]), float(std_raw[2]))
                if std_raw is not None
                else None
            ),
            image_transform_config=[
                TransformSpec.from_dict(item) for item in data.get("image_transform_config", [])
            ],
            model_specific_preprocessing=dict(data.get("model_specific_preprocessing", {})),
        )


@dataclass
class ThresholdConfig:
    """Independent per-(model_name, category) operating threshold configuration.

    Notes:
        - `image_threshold` and `pixel_threshold` are strictly separated and never assumed equal.
        - `target_fpr` is a *nominal target*, not an exact empirical guarantee on finite
          validation sets (especially with small `num_val_samples` or quantile interpolation).
        - Recording `num_val_samples`, `target_fpr`, `quantile_method`, and `comparison_op`
          makes calibration 100% reproducible given the same validation scores.
        - When `pixel_threshold` is calibrated from normal-only validation, calibration MUST
          be performed on validation anomaly maps AFTER applying the exact same alignment
          (`original_size`) used during Evaluation.
    """

    model_name: str
    category: str
    image_threshold: float | None = None
    pixel_threshold: float | None = None
    calibration_method: str = "normal_val_quantile"
    target_fpr: float | None = 0.05
    pixel_target_fpr: float | None = None
    quantile_method: str = "linear"
    comparison_op: ComparisonOp = ">"
    num_val_samples: int = 0
    pixel_alignment_resolution: str = "original_size"

    def __post_init__(self) -> None:
        if self.comparison_op not in (">", ">="):
            raise ValueError(
                f"comparison_op must be '>' or '>=', got {self.comparison_op!r}."
            )
        if self.num_val_samples < 0:
            raise ValueError(f"num_val_samples must be >= 0, got {self.num_val_samples}.")

    def classify_image(self, anomaly_score: float) -> PredictionStatus:
        """Apply `image_threshold` with `comparison_op` to classify Normal vs Anomaly."""
        if self.image_threshold is None:
            raise ValueError(
                f"image_threshold is not set for ({self.model_name}, {self.category})."
            )
        if self.comparison_op == ">":
            is_anom = float(anomaly_score) > self.image_threshold
        else:
            is_anom = float(anomaly_score) >= self.image_threshold
        return "Anomaly" if is_anom else "Normal"

    def binarize_anomaly_map(self, anomaly_map: np.ndarray) -> np.ndarray:
        """Apply `pixel_threshold` with `comparison_op` to produce a `{0, 1}` uint8 mask."""
        if self.pixel_threshold is None:
            raise ValueError(
                f"pixel_threshold is not set for ({self.model_name}, {self.category})."
            )
        arr = np.asarray(anomaly_map, dtype=np.float32)
        if self.comparison_op == ">":
            return (arr > self.pixel_threshold).astype(np.uint8)
        return (arr >= self.pixel_threshold).astype(np.uint8)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThresholdConfig":
        return cls(**data)


def calibrate_quantile_threshold(
    normal_scores: Sequence[float] | np.ndarray | None,
    target_fpr: float = 0.05,
    quantile_method: str = "linear",
) -> float:
    """Compute threshold `T = Q_{1 - target_fpr}(S_normal)` from normal validation scores.

    Guardrail:
        Explicitly disallows validation-based calibration when validation scores are
        missing/empty (e.g., `val_ratio=0.0`). Never substitute official test data.
    """
    if normal_scores is None:
        raise ValueError(
            "Validation-based threshold calibration requires normal validation scores "
            "(not allowed when val_ratio=0.0; never use the official test set)."
        )
    scores = np.asarray(normal_scores, dtype=np.float64).ravel()
    if scores.size == 0:
        raise ValueError(
            "normal_scores is empty. Validation-based threshold calibration is disallowed "
            "without a non-empty normal validation split (val_ratio > 0.0)."
        )
    if not (0.0 <= target_fpr < 1.0):
        raise ValueError(f"target_fpr must satisfy 0.0 <= target_fpr < 1.0, got {target_fpr}.")

    q = 1.0 - float(target_fpr)
    return float(np.quantile(scores, q, method=quantile_method))


def calibrate_threshold_config(
    model_name: str,
    category: str,
    normal_val_image_scores: Sequence[float] | np.ndarray | None,
    normal_val_aligned_maps: Sequence[np.ndarray] | np.ndarray | None = None,
    target_fpr: float = 0.05,
    pixel_target_fpr: float | None = None,
    quantile_method: str = "linear",
    comparison_op: ComparisonOp = ">",
    pixel_alignment_resolution: str = "original_size",
) -> ThresholdConfig:
    """Calibrate per-(model, category) `image_threshold` (and optional `pixel_threshold`).

    `normal_val_aligned_maps`, when supplied, MUST already be aligned to
    `pixel_alignment_resolution` (default `original_size`) using the exact same
    `align_anomaly_map` step used during Evaluation.
    """
    img_threshold = calibrate_quantile_threshold(
        normal_scores=normal_val_image_scores,
        target_fpr=target_fpr,
        quantile_method=quantile_method,
    )
    num_val = int(np.asarray(normal_val_image_scores).ravel().size)

    pix_threshold: float | None = None
    resolved_pix_fpr: float | None = None
    if normal_val_aligned_maps is not None:
        resolved_pix_fpr = target_fpr if pixel_target_fpr is None else pixel_target_fpr
        if isinstance(normal_val_aligned_maps, np.ndarray):
            pix_scores = normal_val_aligned_maps.ravel()
        else:
            if len(normal_val_aligned_maps) == 0:
                raise ValueError("normal_val_aligned_maps must not be empty when provided.")
            pix_scores = np.concatenate(
                [np.asarray(m, dtype=np.float32).ravel() for m in normal_val_aligned_maps]
            )
        pix_threshold = calibrate_quantile_threshold(
            normal_scores=pix_scores,
            target_fpr=resolved_pix_fpr,
            quantile_method=quantile_method,
        )

    return ThresholdConfig(
        model_name=model_name,
        category=category,
        image_threshold=img_threshold,
        pixel_threshold=pix_threshold,
        calibration_method="normal_val_quantile",
        target_fpr=float(target_fpr),
        pixel_target_fpr=float(resolved_pix_fpr) if resolved_pix_fpr is not None else None,
        quantile_method=quantile_method,
        comparison_op=comparison_op,
        num_val_samples=num_val,
        pixel_alignment_resolution=pixel_alignment_resolution,
    )


@dataclass
class ModelConfig:
    """Persistable per-(model, category) configuration stored alongside model artifacts.

    Bundles preprocessing, thresholds, hyperparameters, and the explicit image-level
    scoring formula (`scoring_method`) so checkpoints reload deterministically.
    """

    model_name: str
    category: str
    scoring_method: str
    preprocessing: PreprocessingConfig
    thresholds: ThresholdConfig
    hyperparameters: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.scoring_method or not self.scoring_method.strip():
            raise ValueError(
                "scoring_method must be documented (e.g., 'max_reconstruction_mse', "
                "'max_mahalanobis_map', 'reweighted_max_patch_distance')."
            )
        if self.thresholds.model_name != self.model_name or self.thresholds.category != self.category:
            raise ValueError(
                "ThresholdConfig (model_name, category) must match ModelConfig "
                f"({self.model_name}, {self.category})."
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "category": self.category,
            "scoring_method": self.scoring_method,
            "preprocessing": self.preprocessing.to_dict(),
            "thresholds": self.thresholds.to_dict(),
            "hyperparameters": dict(self.hyperparameters),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ModelConfig":
        return cls(
            model_name=str(data["model_name"]),
            category=str(data["category"]),
            scoring_method=str(data["scoring_method"]),
            preprocessing=PreprocessingConfig.from_dict(data["preprocessing"]),
            thresholds=ThresholdConfig.from_dict(data["thresholds"]),
            hyperparameters=dict(data.get("hyperparameters", {})),
        )

    def save_json(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return out_path

    @classmethod
    def load_json(cls, path: str | Path) -> "ModelConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)


class BaseAnomalyDetector(ABC):
    """Abstract base interface implemented by all anomaly detection models."""

    model_name: str
    category: str
    config: ModelConfig

    @abstractmethod
    def predict(self, image: Any) -> PredictionResult:
        """Run inference on a single image and return a standardized `PredictionResult`."""

    @abstractmethod
    def save(self, artifact_dir: str | Path) -> None:
        """Persist model weights/statistics and `ModelConfig` JSON to `artifact_dir`."""

    @classmethod
    @abstractmethod
    def load(cls, artifact_dir: str | Path) -> "BaseAnomalyDetector":
        """Reload model weights/statistics and `ModelConfig` JSON from `artifact_dir`."""
