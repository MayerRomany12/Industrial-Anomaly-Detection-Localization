"""Shared model interfaces and persistable configuration schemas."""

from src.models.base import (
    BaseAnomalyDetector,
    ComparisonOp,
    ModelConfig,
    PredictionResult,
    PredictionStatus,
    PreprocessingConfig,
    ThresholdConfig,
    TransformSpec,
    calibrate_quantile_threshold,
    calibrate_threshold_config,
)

__all__ = [
    "BaseAnomalyDetector",
    "ComparisonOp",
    "ModelConfig",
    "PredictionResult",
    "PredictionStatus",
    "PreprocessingConfig",
    "ThresholdConfig",
    "TransformSpec",
    "calibrate_quantile_threshold",
    "calibrate_threshold_config",
]
