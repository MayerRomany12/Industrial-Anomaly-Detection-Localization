"""Convolutional Autoencoder anomaly detection & localization package."""

from src.models.autoencoder.architecture import (
    ConvAutoencoder,
    compute_image_anomaly_score,
    compute_ssim_map,
    create_gaussian_window,
)
from src.models.autoencoder.detector import (
    AUTOENCODER_MODEL_NAME,
    AUTOENCODER_SCORING_METHOD,
    AutoencoderDetector,
    predict_image,
)
from src.models.autoencoder.trainer import (
    AutoencoderTrainConfig,
    calibrate_thresholds_on_val,
    evaluate_autoencoder_category,
    train_autoencoder_category,
)

__all__ = [
    "AUTOENCODER_MODEL_NAME",
    "AUTOENCODER_SCORING_METHOD",
    "AutoencoderDetector",
    "AutoencoderTrainConfig",
    "ConvAutoencoder",
    "calibrate_thresholds_on_val",
    "compute_image_anomaly_score",
    "compute_ssim_map",
    "create_gaussian_window",
    "evaluate_autoencoder_category",
    "predict_image",
    "train_autoencoder_category",
]
