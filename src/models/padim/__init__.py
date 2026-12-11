"""PaDiM (Patch Distribution Modeling) anomaly detection and localization package."""

from src.models.padim.detector import (
    PADIM_MODEL_NAME,
    PADIM_SCORING_METHOD,
    PaDiMDetector,
)
from src.models.padim.feature_extractor import (
    BACKBONE_REGISTRY,
    PaDiMFeatureExtractor,
    sample_channel_indices,
)
from src.models.padim.model import PaDiMConfig, PaDiMModel
from src.models.padim.trainer import (
    build_padim_preprocessing_config,
    calibrate_thresholds_on_val,
    evaluate_padim_category,
    fit_padim_category,
)

__all__ = [
    "BACKBONE_REGISTRY",
    "PADIM_MODEL_NAME",
    "PADIM_SCORING_METHOD",
    "PaDiMConfig",
    "PaDiMDetector",
    "PaDiMFeatureExtractor",
    "PaDiMModel",
    "build_padim_preprocessing_config",
    "calibrate_thresholds_on_val",
    "evaluate_padim_category",
    "fit_padim_category",
    "sample_channel_indices",
]
