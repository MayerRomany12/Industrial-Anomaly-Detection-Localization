"""Reusable PatchCore detector implementing BaseAnomalyDetector & artifact serialization."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from src.data.transforms import build_image_transform
from src.models.base import BaseAnomalyDetector, ModelConfig, PredictionResult
from src.models.patchcore.anomaly_map import PatchCoreAnomalyScorer, ScoringConfig
from src.models.patchcore.config import (
    PATCHCORE_ARTIFACT_FORMAT,
    PATCHCORE_FORMAT_VERSION,
    PATCHCORE_MODEL_NAME,
    PatchCoreConfig,
    validate_mvtec_category,
)
from src.models.patchcore.coreset import CoresetConfig, validate_patch_embeddings
from src.models.patchcore.feature_extractor import (
    PatchCoreFeatureExtractor,
    PatchFeatureConfig,
)
from src.models.patchcore.memory_bank import MemoryBankMetadata, PatchCoreMemoryBank
from src.models.patchcore.nearest_neighbor import NearestNeighborConfig


class PatchCoreDetector(BaseAnomalyDetector):
    """Category-specific PatchCore detector implementing `BaseAnomalyDetector`.

    Reuses:
    - Shared preprocessing transforms (`build_image_transform` driven by `ModelConfig.preprocessing`).
    - Shared anomaly map bilinear alignment (`align_anomaly_map` inside `generate_anomaly_maps`).
    - Shared `ModelConfig` & `PredictionResult` contract (`src/models/base.py`).

    Artifact Persistence (`save` / `load`):
    - Stores `config.json` (`ModelConfig`) and `memory_bank.pt` (`weights_only=True` safe)
      inside the target artifact directory (default under gitignored `artifacts/patchcore/<cat>`).
    - Pretrained `WideResNet50-2` weights (`IMAGENET1K_V1`) are reloaded deterministically
      without duplicating 263 MB per category. When `weights_name=None` (offline synthetic
      unit tests), `backbone_state_dict` is included automatically so save/load preserves
      exact prediction parity.
    """

    def __init__(
        self,
        category: str,
        memory_bank: PatchCoreMemoryBank,
        feature_extractor: PatchCoreFeatureExtractor,
        config: ModelConfig,
        nn_config: NearestNeighborConfig | None = None,
        scoring_config: ScoringConfig | None = None,
        coreset_config: CoresetConfig | None = None,
        device: str | torch.device | None = None,
    ) -> None:
        valid_cat = validate_mvtec_category(category)
        if memory_bank.category != valid_cat:
            raise ValueError(
                f"Memory bank category '{memory_bank.category}' does not match detector "
                f"category '{valid_cat}'."
            )
        if config.model_name != PATCHCORE_MODEL_NAME:
            raise ValueError(
                f"ModelConfig.model_name must be '{PATCHCORE_MODEL_NAME}', got {config.model_name!r}."
            )
        if config.category != valid_cat:
            raise ValueError(
                f"ModelConfig.category '{config.category}' does not match '{valid_cat}'."
            )

        validate_patch_embeddings(memory_bank.tensor)

        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.model_name = PATCHCORE_MODEL_NAME
        self.category = valid_cat
        self.config = config
        self.memory_bank = memory_bank
        self.feature_extractor = feature_extractor.to(self.device)
        self.feature_extractor.eval()

        resolved_scoring = (
            scoring_config
            if scoring_config is not None
            else ScoringConfig.from_dict(
                config.hyperparameters.get("scoring_config", {})
            )
        )
        resolved_nn = (
            nn_config
            if nn_config is not None
            else NearestNeighborConfig.from_dict(
                config.hyperparameters.get("nn_config", {})
            )
        )
        self.coreset_config = (
            coreset_config
            if coreset_config is not None
            else CoresetConfig.from_dict(
                config.hyperparameters.get("coreset_config", {})
            )
        )

        # Ensure NN device matches detector execution device unless overridden explicitly
        if resolved_nn.device != str(self.device):
            resolved_nn = NearestNeighborConfig(
                backend=resolved_nn.backend,
                query_chunk_size=resolved_nn.query_chunk_size,
                memory_chunk_size=resolved_nn.memory_chunk_size,
                device=str(self.device),
                keep_memory_on_cpu=resolved_nn.keep_memory_on_cpu,
                distance_compute_mode=resolved_nn.distance_compute_mode,
                refine_top_distances=resolved_nn.refine_top_distances,
            )

        self.scorer = PatchCoreAnomalyScorer(
            feature_extractor=self.feature_extractor,
            memory_bank=self.memory_bank,
            nn_config=resolved_nn,
            scoring_config=resolved_scoring,
            device=self.device,
        )

        geom = config.preprocessing.to_geometric_config()
        self._image_transform = build_image_transform(
            geometric=geom,
            normalization=config.preprocessing.normalization,
            mean=config.preprocessing.normalization_mean,
            std=config.preprocessing.normalization_std,
            photometric_transform=None,
        )

    def _prepare_single_input(
        self,
        image: str | Path | Image.Image | np.ndarray | torch.Tensor,
        original_size: tuple[int, int] | None = None,
    ) -> tuple[torch.Tensor, tuple[int, int]]:
        """Convert supported input image types to `(1, 3, H, W)` normalized tensor + `orig_hw`."""
        if isinstance(image, (str, Path)):
            path = Path(image)
            if not path.is_file():
                raise FileNotFoundError(f"Input image file not found: {path}")
            with Image.open(path) as raw:
                orig_w, orig_h = raw.size
                pil_rgb = raw.convert("RGB")
            tensor = self._image_transform(pil_rgb).unsqueeze(0)
            return tensor, (orig_h, orig_w) if original_size is None else original_size

        if isinstance(image, Image.Image):
            orig_w, orig_h = image.size
            if orig_w <= 0 or orig_h <= 0:
                raise ValueError(f"Invalid PIL image size: {(orig_w, orig_h)}.")
            tensor = self._image_transform(image.convert("RGB")).unsqueeze(0)
            return tensor, (orig_h, orig_w) if original_size is None else original_size

        if isinstance(image, np.ndarray):
            arr = image
            if arr.size == 0:
                raise ValueError("Input numpy image array is empty.")
            if not np.isfinite(arr).all():
                raise ValueError("Input numpy image contains NaN or Inf values.")
            if arr.ndim == 2:
                if arr.dtype != np.uint8:
                    scale = 255.0 if float(arr.max()) <= 1.0 and float(arr.min()) >= 0.0 else 1.0
                    arr = np.clip(arr * scale, 0.0, 255.0).astype(np.uint8)
                pil_rgb = Image.fromarray(arr).convert("RGB")
            elif arr.ndim == 3 and arr.shape[2] in (1, 3, 4):
                if arr.dtype != np.uint8:
                    scale = 255.0 if float(arr.max()) <= 1.0 and float(arr.min()) >= 0.0 else 1.0
                    arr = np.clip(arr * scale, 0.0, 255.0).astype(np.uint8)
                if arr.shape[2] == 1:
                    arr = arr[:, :, 0]
                pil_rgb = Image.fromarray(arr).convert("RGB")
            else:
                raise ValueError(
                    f"Unsupported numpy image shape {arr.shape}; expected (H, W) or (H, W, 1|3|4)."
                )
            orig_w, orig_h = pil_rgb.size
            tensor = self._image_transform(pil_rgb).unsqueeze(0)
            return tensor, (orig_h, orig_w) if original_size is None else original_size

        if isinstance(image, torch.Tensor):
            t = image.detach().to(dtype=torch.float32)
            if t.ndim == 3:
                t = t.unsqueeze(0)
            if t.ndim != 4 or t.shape[0] != 1 or t.shape[1] != 3:
                raise ValueError(
                    f"Tensor image must have shape (3, H, W) or (1, 3, H, W), got {tuple(t.shape)}."
                )
            if not torch.isfinite(t).all():
                raise ValueError("Input tensor image contains NaN or Inf values.")
            expected_hw = self.config.preprocessing.final_size
            if tuple(t.shape[2:]) != expected_hw:
                t = torch.nn.functional.interpolate(
                    t, size=expected_hw, mode="bilinear", align_corners=False
                )
            orig_hw = original_size if original_size is not None else expected_hw
            return t, orig_hw

        raise TypeError(
            "image must be a file path, PIL.Image.Image, numpy.ndarray, or torch.Tensor, "
            f"got {type(image).__name__}."
        )

    @torch.inference_mode()
    def predict(
        self,
        image: Any,
        original_size: tuple[int, int] | None = None,
    ) -> PredictionResult:
        """Run single-image PatchCore inference and return standardized `PredictionResult`."""
        x, target_hw = self._prepare_single_input(image, original_size=original_size)
        x = x.to(self.device, non_blocking=True)

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()

        out = self.scorer.score_batch(
            images=x,
            target_size=target_hw,
            smooth_at_size=self.config.preprocessing.final_size,
            measure_memory=False,
        )

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        anomaly_score = float(out.image_scores[0])
        if not math.isfinite(anomaly_score):
            raise RuntimeError(f"Non-finite anomaly_score computed: {anomaly_score}.")

        assert isinstance(out.anomaly_maps, np.ndarray)
        aligned_map = np.ascontiguousarray(out.anomaly_maps[0], dtype=np.float32)
        if not np.all(np.isfinite(aligned_map)):
            raise RuntimeError("Non-finite values detected in predicted anomaly_map.")

        if self.config.thresholds.image_threshold is not None:
            status = self.config.thresholds.classify_image(anomaly_score)
        else:
            status = "Normal"

        return PredictionResult(
            model_name=self.model_name,
            category=self.category,
            status=status,
            anomaly_score=anomaly_score,
            anomaly_map=aligned_map,
            anomaly_map_size=(int(aligned_map.shape[0]), int(aligned_map.shape[1])),
            inference_time_ms=float(elapsed_ms),
            image_threshold=self.config.thresholds.image_threshold,
            pixel_threshold=self.config.thresholds.pixel_threshold,
        )

    def update_thresholds(self, thresholds: Any) -> None:
        """Update persisted `ThresholdConfig` after validation calibration."""
        if thresholds.model_name != self.model_name or thresholds.category != self.category:
            raise ValueError(
                f"ThresholdConfig ({thresholds.model_name}, {thresholds.category}) does not "
                f"match detector ({self.model_name}, {self.category})."
            )
        self.config.thresholds = thresholds

    def save(
        self,
        artifact_dir: str | Path,
        save_backbone_weights: bool | None = None,
    ) -> None:
        """Persist `memory_bank.pt` and `config.json` to `artifact_dir`.

        By default, pretrained backbone weights (`weights_name` != None) are NOT
        duplicated per category (keeping artifact size to the memory bank only).
        When `weights_name is None` (offline synthetic tests), `backbone_state_dict`
        is included automatically unless `save_backbone_weights=False`.
        """
        out_dir = Path(artifact_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        include_backbone = (
            (self.feature_extractor.config.weights_name is None)
            if save_backbone_weights is None
            else bool(save_backbone_weights)
        )

        payload: dict[str, Any] = {
            "artifact_format": PATCHCORE_ARTIFACT_FORMAT,
            "format_version": PATCHCORE_FORMAT_VERSION,
            "model_name": PATCHCORE_MODEL_NAME,
            "category": self.category,
            "memory_bank": self.memory_bank.tensor.detach().cpu().contiguous(),
            "embedding_dim": int(self.memory_bank.feature_dim),
            "num_patches": int(self.memory_bank.num_patches),
            "selected_indices": (
                self.memory_bank.selected_indices.detach().cpu().contiguous()
                if self.memory_bank.selected_indices is not None
                else None
            ),
            "metadata": self.memory_bank.metadata.to_dict(),
            "feature_config": self.feature_extractor.config.to_dict(),
            "coreset_config": self.coreset_config.to_dict(),
            "nn_config": self.scorer.nn_searcher.config.to_dict(),
            "scoring_config": self.scorer.scoring_config.to_dict(),
            "has_backbone_state_dict": include_backbone,
            "backbone_state_dict": (
                {
                    k: v.detach().cpu()
                    for k, v in self.feature_extractor.backbone.backbone.state_dict().items()
                }
                if include_backbone
                else None
            ),
        }

        torch.save(payload, out_dir / "memory_bank.pt")
        self.config.save_json(out_dir / "config.json")

    @classmethod
    def load(
        cls,
        artifact_dir: str | Path,
        device: str | torch.device | None = None,
        map_location: str | torch.device | None = None,
    ) -> "PatchCoreDetector":
        """Reload and strictly validate a saved `PatchCoreDetector` from `artifact_dir`."""
        in_dir = Path(artifact_dir)
        config_path = in_dir / "config.json"
        ckpt_path = in_dir / "memory_bank.pt"

        if not config_path.is_file():
            raise FileNotFoundError(f"Missing PatchCore config file: {config_path}")
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Missing PatchCore memory-bank file: {ckpt_path}")

        config = ModelConfig.load_json(config_path)
        if config.model_name != PATCHCORE_MODEL_NAME:
            raise ValueError(
                f"Incompatible model_name in config.json: expected '{PATCHCORE_MODEL_NAME}', "
                f"got {config.model_name!r}."
            )
        validate_mvtec_category(config.category)

        resolved_map_loc = map_location if map_location is not None else "cpu"
        payload = torch.load(ckpt_path, map_location=resolved_map_loc, weights_only=True)
        if not isinstance(payload, dict):
            raise ValueError(f"Corrupted memory_bank.pt payload at {ckpt_path}: expected dict.")

        fmt = payload.get("artifact_format")
        ver = payload.get("format_version")
        if fmt != PATCHCORE_ARTIFACT_FORMAT or ver != PATCHCORE_FORMAT_VERSION:
            raise ValueError(
                f"Incompatible artifact format/version: got ({fmt!r}, {ver!r}), "
                f"expected ({PATCHCORE_ARTIFACT_FORMAT!r}, {PATCHCORE_FORMAT_VERSION})."
            )
        if payload.get("model_name") != PATCHCORE_MODEL_NAME:
            raise ValueError(
                f"Incompatible model_name in memory_bank.pt: {payload.get('model_name')!r}."
            )
        ckpt_cat = payload.get("category")
        if ckpt_cat != config.category:
            raise ValueError(
                f"Category mismatch between config.json ({config.category!r}) and "
                f"memory_bank.pt ({ckpt_cat!r})."
            )

        required_keys = (
            "memory_bank",
            "embedding_dim",
            "num_patches",
            "metadata",
            "feature_config",
            "coreset_config",
            "nn_config",
            "scoring_config",
        )
        missing_keys = [k for k in required_keys if k not in payload]
        if missing_keys:
            raise ValueError(f"Incomplete memory_bank.pt missing required keys: {missing_keys}.")

        mem_tensor = validate_patch_embeddings(payload["memory_bank"])
        if int(mem_tensor.shape[0]) != int(payload["num_patches"]) or int(
            mem_tensor.shape[1]
        ) != int(payload["embedding_dim"]):
            raise ValueError(
                f"Memory bank shape {tuple(mem_tensor.shape)} does not match recorded "
                f"({payload['num_patches']}, {payload['embedding_dim']})."
            )

        metadata = MemoryBankMetadata.from_dict(payload["metadata"])
        memory_bank = PatchCoreMemoryBank(
            category=config.category,
            embeddings=mem_tensor,
            metadata=metadata,
            selected_indices=payload.get("selected_indices"),
        )

        feature_cfg = PatchFeatureConfig.from_dict(payload["feature_config"])
        coreset_cfg = CoresetConfig.from_dict(payload["coreset_config"])
        nn_cfg = NearestNeighborConfig.from_dict(payload["nn_config"])
        scoring_cfg = ScoringConfig.from_dict(payload["scoring_config"])

        if scoring_cfg.scoring_method != config.scoring_method:
            raise ValueError(
                f"Scoring method mismatch: config.json={config.scoring_method!r} vs "
                f"memory_bank.pt={scoring_cfg.scoring_method!r}."
            )

        target_device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )

        feature_extractor = PatchCoreFeatureExtractor(config=feature_cfg)
        if payload.get("has_backbone_state_dict") and payload.get("backbone_state_dict") is not None:
            feature_extractor.backbone.backbone.load_state_dict(
                payload["backbone_state_dict"], strict=True
            )
        feature_extractor = feature_extractor.to(target_device)
        feature_extractor.eval()

        return cls(
            category=config.category,
            memory_bank=memory_bank,
            feature_extractor=feature_extractor,
            config=config,
            nn_config=nn_cfg,
            scoring_config=scoring_cfg,
            coreset_config=coreset_cfg,
            device=target_device,
        )

    @classmethod
    def from_config(
        cls,
        category: str,
        memory_bank: PatchCoreMemoryBank,
        feature_extractor: PatchCoreFeatureExtractor,
        patchcore_config: PatchCoreConfig,
        thresholds: Any = None,
        extra_hyperparameters: dict[str, Any] | None = None,
        device: str | torch.device | None = None,
    ) -> "PatchCoreDetector":
        """Convenience constructor building `ModelConfig` from `PatchCoreConfig`."""
        model_config = patchcore_config.build_model_config(
            category=category,
            thresholds=thresholds,
            extra_hyperparameters=extra_hyperparameters,
        )
        return cls(
            category=category,
            memory_bank=memory_bank,
            feature_extractor=feature_extractor,
            config=model_config,
            nn_config=patchcore_config.nn_config,
            scoring_config=patchcore_config.scoring_config,
            coreset_config=patchcore_config.coreset_config,
            device=device,
        )
