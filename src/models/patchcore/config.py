"""Configuration, shared contract bridging, and artifact path helpers for PatchCore."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from src.data.constants import (
    DEFAULT_IMAGE_SIZE,
    DEFAULT_SEED,
    DEFAULT_VAL_RATIO,
    IMAGENET_MEAN,
    IMAGENET_STD,
    MVTEC_CATEGORIES,
)
from src.data.transforms import GeometricConfig, NormalizationPreset
from src.models.base import (
    ComparisonOp,
    ModelConfig,
    PreprocessingConfig,
    ThresholdConfig,
    TransformSpec,
)
from src.models.patchcore.anomaly_map import ScoringConfig
from src.models.patchcore.coreset import CoresetConfig
from src.models.patchcore.feature_extractor import PatchFeatureConfig
from src.models.patchcore.nearest_neighbor import NearestNeighborConfig

PATCHCORE_MODEL_NAME: str = "patchcore"
PATCHCORE_ARTIFACT_FORMAT: str = "patchcore_artifact_v1"
PATCHCORE_FORMAT_VERSION: int = 1
DEFAULT_ARTIFACTS_ROOT: Path = Path("artifacts") / "patchcore"


def validate_mvtec_category(category: str) -> str:
    """Validate that `category` is one of the 15 supported MVTec AD categories."""
    if not isinstance(category, str) or category not in MVTEC_CATEGORIES:
        raise ValueError(
            f"Invalid MVTec AD category {category!r}. "
            f"Valid categories: {list(MVTEC_CATEGORIES)}"
        )
    return category


def default_artifact_dir(
    category: str,
    artifacts_root: str | Path = DEFAULT_ARTIFACTS_ROOT,
) -> Path:
    """Return the per-category artifact directory outside Git-tracked source paths."""
    valid_cat = validate_mvtec_category(category)
    return Path(artifacts_root) / valid_cat


@dataclass(frozen=True)
class PatchCoreConfig:
    """Complete configuration bundle for training, calibrating, and running PatchCore.

    Reuses the shared `src/data/` geometric & ImageNet normalization settings without
    duplicating preprocessing pipelines.
    """

    image_size: tuple[int, int] = DEFAULT_IMAGE_SIZE
    center_crop: tuple[int, int] | None = (224, 224)
    normalization: NormalizationPreset = "imagenet"
    val_ratio: float = DEFAULT_VAL_RATIO
    seed: int = DEFAULT_SEED
    batch_size: int = 8
    eval_batch_size: int = 8
    num_workers: int = 0
    feature_config: PatchFeatureConfig = field(default_factory=PatchFeatureConfig)
    coreset_config: CoresetConfig = field(default_factory=CoresetConfig)
    nn_config: NearestNeighborConfig = field(default_factory=NearestNeighborConfig)
    scoring_config: ScoringConfig = field(default_factory=ScoringConfig)
    target_fpr: float = 0.05
    pixel_target_fpr: float | None = 0.01
    quantile_method: str = "linear"
    comparison_op: ComparisonOp = ">"

    def __post_init__(self) -> None:
        geom = GeometricConfig(image_size=self.image_size, center_crop=self.center_crop)
        object.__setattr__(self, "image_size", geom.image_size)
        object.__setattr__(self, "center_crop", geom.center_crop)

        if not (0.0 <= self.val_ratio < 1.0):
            raise ValueError(
                f"val_ratio must satisfy 0.0 <= val_ratio < 1.0, got {self.val_ratio}."
            )
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size}.")
        if self.eval_batch_size < 1:
            raise ValueError(f"eval_batch_size must be >= 1, got {self.eval_batch_size}.")
        if self.num_workers < 0:
            raise ValueError(f"num_workers must be >= 0, got {self.num_workers}.")
        if not (0.0 <= self.target_fpr < 1.0):
            raise ValueError(
                f"target_fpr must satisfy 0.0 <= target_fpr < 1.0, got {self.target_fpr}."
            )
        if self.pixel_target_fpr is not None and not (0.0 <= self.pixel_target_fpr < 1.0):
            raise ValueError(
                f"pixel_target_fpr must satisfy 0.0 <= pixel_target_fpr < 1.0, "
                f"got {self.pixel_target_fpr}."
            )
        if self.comparison_op not in (">", ">="):
            raise ValueError(
                f"comparison_op must be '>' or '>=', got {self.comparison_op!r}."
            )

    @property
    def final_size(self) -> tuple[int, int]:
        return GeometricConfig(
            image_size=self.image_size, center_crop=self.center_crop
        ).final_size

    def to_preprocessing_config(self) -> PreprocessingConfig:
        """Build declarative `PreprocessingConfig` compatible with `src/models/base.py`."""
        specs: list[TransformSpec] = [
            TransformSpec(
                transform_name="resize",
                parameters={"image_size": list(self.image_size), "interpolation": "bilinear"},
            )
        ]
        if self.center_crop is not None:
            specs.append(
                TransformSpec(
                    transform_name="center_crop",
                    parameters={"center_crop": list(self.center_crop)},
                )
            )
        if self.normalization == "imagenet":
            specs.append(
                TransformSpec(
                    transform_name="imagenet_normalization",
                    parameters={"mean": list(IMAGENET_MEAN), "std": list(IMAGENET_STD)},
                )
            )
        else:
            specs.append(
                TransformSpec(
                    transform_name=f"{self.normalization}_normalization",
                    parameters={},
                )
            )

        return PreprocessingConfig(
            image_size=self.image_size,
            center_crop=self.center_crop,
            normalization=self.normalization,
            image_transform_config=specs,
            model_specific_preprocessing={
                "artifact_format": PATCHCORE_ARTIFACT_FORMAT,
                "format_version": PATCHCORE_FORMAT_VERSION,
                "feature_config": self.feature_config.to_dict(),
                "scoring_config": self.scoring_config.to_dict(),
            },
        )

    def build_model_config(
        self,
        category: str,
        thresholds: ThresholdConfig | None = None,
        extra_hyperparameters: dict[str, Any] | None = None,
    ) -> ModelConfig:
        """Build a persistable `ModelConfig` conforming to `src/models/base.py`."""
        valid_cat = validate_mvtec_category(category)
        resolved_thresholds = (
            thresholds
            if thresholds is not None
            else ThresholdConfig(
                model_name=PATCHCORE_MODEL_NAME,
                category=valid_cat,
                image_threshold=None,
                pixel_threshold=None,
                calibration_method="uncalibrated",
                target_fpr=self.target_fpr,
                pixel_target_fpr=self.pixel_target_fpr,
                quantile_method=self.quantile_method,
                comparison_op=self.comparison_op,
                num_val_samples=0,
                pixel_alignment_resolution="original_size",
            )
        )
        hyperparameters: dict[str, Any] = {
            "artifact_format": PATCHCORE_ARTIFACT_FORMAT,
            "format_version": PATCHCORE_FORMAT_VERSION,
            "val_ratio": float(self.val_ratio),
            "seed": int(self.seed),
            "batch_size": int(self.batch_size),
            "eval_batch_size": int(self.eval_batch_size),
            "feature_config": self.feature_config.to_dict(),
            "coreset_config": self.coreset_config.to_dict(),
            "nn_config": self.nn_config.to_dict(),
            "scoring_config": self.scoring_config.to_dict(),
        }
        if extra_hyperparameters:
            hyperparameters.update(extra_hyperparameters)

        return ModelConfig(
            model_name=PATCHCORE_MODEL_NAME,
            category=valid_cat,
            scoring_method=self.scoring_config.scoring_method,
            preprocessing=self.to_preprocessing_config(),
            thresholds=resolved_thresholds,
            hyperparameters=hyperparameters,
        )

    def to_dict(self) -> dict[str, Any]:
        raw = asdict(self)
        raw["image_size"] = list(self.image_size)
        raw["center_crop"] = list(self.center_crop) if self.center_crop is not None else None
        raw["feature_config"] = self.feature_config.to_dict()
        raw["coreset_config"] = self.coreset_config.to_dict()
        raw["nn_config"] = self.nn_config.to_dict()
        raw["scoring_config"] = self.scoring_config.to_dict()
        return raw

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PatchCoreConfig":
        img_sz = tuple(int(v) for v in data.get("image_size", DEFAULT_IMAGE_SIZE))
        crop_raw = data.get("center_crop", (224, 224))
        crop = (int(crop_raw[0]), int(crop_raw[1])) if crop_raw is not None else None
        return cls(
            image_size=(img_sz[0], img_sz[1]),
            center_crop=crop,
            normalization=data.get("normalization", "imagenet"),
            val_ratio=float(data.get("val_ratio", DEFAULT_VAL_RATIO)),
            seed=int(data.get("seed", DEFAULT_SEED)),
            batch_size=int(data.get("batch_size", 8)),
            eval_batch_size=int(data.get("eval_batch_size", 8)),
            num_workers=int(data.get("num_workers", 0)),
            feature_config=PatchFeatureConfig.from_dict(data.get("feature_config", {})),
            coreset_config=CoresetConfig.from_dict(data.get("coreset_config", {})),
            nn_config=NearestNeighborConfig.from_dict(data.get("nn_config", {})),
            scoring_config=ScoringConfig.from_dict(data.get("scoring_config", {})),
            target_fpr=float(data.get("target_fpr", 0.05)),
            pixel_target_fpr=(
                float(data["pixel_target_fpr"])
                if data.get("pixel_target_fpr") is not None
                else None
            ),
            quantile_method=str(data.get("quantile_method", "linear")),
            comparison_op=data.get("comparison_op", ">"),
        )
