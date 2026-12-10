"""Public exports for Authentic EfficientAD-M (Medium)."""

from src.models.efficientad.architecture import AutoEncoder, EfficientADModel, PDNMedium
from src.models.efficientad.detector import (
    EFFICIENTAD_MODEL_NAME,
    EFFICIENTAD_SCORING_METHOD,
    EfficientADDetector,
)
from src.models.efficientad.trainer import (
    EfficientADTrainConfig,
    ImagenettePenaltyDataset,
    calibrate_thresholds_on_val,
    evaluate_efficientad_category,
    fit_quantile_normalization,
    fit_teacher_normalization,
    train_efficientad_category,
)
from src.models.efficientad.weights import (
    EFFICIENTAD_WEIGHTS_SHA256,
    EFFICIENTAD_WEIGHTS_URL,
    IMAGENETTE_SHA256,
    IMAGENETTE_URL,
    ensure_imagenette_dataset,
    ensure_teacher_medium_weights,
    load_pretrained_teacher_medium,
)

__all__ = [
    "AutoEncoder",
    "EFFICIENTAD_MODEL_NAME",
    "EFFICIENTAD_SCORING_METHOD",
    "EFFICIENTAD_WEIGHTS_SHA256",
    "EFFICIENTAD_WEIGHTS_URL",
    "EfficientADDetector",
    "EfficientADModel",
    "EfficientADTrainConfig",
    "IMAGENETTE_SHA256",
    "IMAGENETTE_URL",
    "ImagenettePenaltyDataset",
    "PDNMedium",
    "calibrate_thresholds_on_val",
    "ensure_imagenette_dataset",
    "ensure_teacher_medium_weights",
    "evaluate_efficientad_category",
    "fit_quantile_normalization",
    "fit_teacher_normalization",
    "load_pretrained_teacher_medium",
    "train_efficientad_category",
]
