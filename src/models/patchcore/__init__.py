"""Public exports for PatchCore anomaly detection and localization."""

from src.models.patchcore.anomaly_map import (
    PatchCoreAnomalyScorer,
    PatchCoreInferenceOutput,
    ScoringConfig,
    ScoringMethod,
    compute_image_anomaly_scores,
    generate_anomaly_maps,
)
from src.models.patchcore.backbone import (
    DEFAULT_BACKBONE_NAME,
    DEFAULT_FEATURE_LAYERS,
    DEFAULT_WEIGHTS_NAME,
    SUPPORTED_BACKBONES,
    PatchCoreBackbone,
    build_backbone_model,
    resolve_backbone_weights,
)
from src.models.patchcore.config import (
    DEFAULT_ARTIFACTS_ROOT,
    PATCHCORE_ARTIFACT_FORMAT,
    PATCHCORE_FORMAT_VERSION,
    PATCHCORE_MODEL_NAME,
    PatchCoreConfig,
    default_artifact_dir,
    validate_mvtec_category,
)
from src.models.patchcore.coreset import (
    CoresetConfig,
    CoresetMethod,
    CoresetSelectionResult,
    CoresetSelector,
    validate_patch_embeddings,
)
from src.models.patchcore.detector import PatchCoreDetector
from src.models.patchcore.evaluator import (
    compute_macro_average,
    evaluate_patchcore_category,
    run_controlled_ablations,
    save_representative_samples,
)
from src.models.patchcore.feature_extractor import (
    AggregationMode,
    MeanMapper,
    PatchAggregator,
    PatchBatchOutput,
    PatchCoreFeatureExtractor,
    PatchFeatureConfig,
    PatchMaker,
    PatchPreprocessing,
)
from src.models.patchcore.memory_bank import (
    MemoryBankMetadata,
    PatchCoreMemoryBank,
    PatchCoreMemoryBankBuilder,
)
from src.models.patchcore.nearest_neighbor import (
    ChunkedExactNearestNeighbor,
    DistanceComputeMode,
    NNBackend,
    NearestNeighborConfig,
    NearestNeighborSearchResult,
    is_faiss_available,
)
from src.models.patchcore.trainer import (
    calibrate_thresholds_on_val,
    train_patchcore_category,
)

__all__ = [
    "AggregationMode",
    "ChunkedExactNearestNeighbor",
    "CoresetConfig",
    "CoresetMethod",
    "CoresetSelectionResult",
    "CoresetSelector",
    "DEFAULT_ARTIFACTS_ROOT",
    "DEFAULT_BACKBONE_NAME",
    "DEFAULT_FEATURE_LAYERS",
    "DEFAULT_WEIGHTS_NAME",
    "DistanceComputeMode",
    "MeanMapper",
    "MemoryBankMetadata",
    "NNBackend",
    "NearestNeighborConfig",
    "NearestNeighborSearchResult",
    "PATCHCORE_ARTIFACT_FORMAT",
    "PATCHCORE_FORMAT_VERSION",
    "PATCHCORE_MODEL_NAME",
    "PatchAggregator",
    "PatchBatchOutput",
    "PatchCoreAnomalyScorer",
    "PatchCoreBackbone",
    "PatchCoreConfig",
    "PatchCoreDetector",
    "PatchCoreFeatureExtractor",
    "PatchCoreInferenceOutput",
    "PatchCoreMemoryBank",
    "PatchCoreMemoryBankBuilder",
    "PatchFeatureConfig",
    "PatchMaker",
    "PatchPreprocessing",
    "SUPPORTED_BACKBONES",
    "ScoringConfig",
    "ScoringMethod",
    "build_backbone_model",
    "calibrate_thresholds_on_val",
    "compute_image_anomaly_scores",
    "compute_macro_average",
    "default_artifact_dir",
    "evaluate_patchcore_category",
    "generate_anomaly_maps",
    "is_faiss_available",
    "resolve_backbone_weights",
    "run_controlled_ablations",
    "save_representative_samples",
    "train_patchcore_category",
    "validate_mvtec_category",
    "validate_patch_embeddings",
]
