"""Reusable PaDiM detector implementing the shared BaseAnomalyDetector contract."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from src.data.transforms import align_anomaly_map, build_image_transform
from src.models.base import BaseAnomalyDetector, ModelConfig, PredictionResult
from src.models.padim.model import PaDiMModel

PADIM_MODEL_NAME = "padim"
PADIM_SCORING_METHOD = "max_mahalanobis_map"


class PaDiMDetector(BaseAnomalyDetector):
    """Inference, artifact persistence, and reload wrapper for PaDiM.

    Follows the shared team contract (`src/models/base.py`):
    - Accepts a single image (file path, `PIL.Image.Image`, RGB `np.ndarray`, or
      preprocessed `(3, H, W)` / `(1, 3, H, W)` `torch.Tensor`).
    - Reconstructs exact train-time preprocessing (`image_size`, `center_crop`,
      ImageNet normalization) from `ModelConfig.preprocessing`.
    - Aligns the continuous smoothed Mahalanobis map to native `original_size`
      using `align_anomaly_map(..., mode="bilinear", align_corners=False)` (`np.float32`).
    - Computes scalar `anomaly_score = float(np.max(anomaly_map))` (higher = more anomalous).
    - Returns standardized `PredictionResult` ready for Evaluation and FastAPI/UI integration.
    """

    def __init__(
        self,
        model: PaDiMModel,
        config: ModelConfig,
        device: str | torch.device | None = None,
    ) -> None:
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.model = model.to(self.device)
        self.model.eval()
        self.config = config
        self.model_name = config.model_name
        self.category = config.category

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
        """Convert supported image types into `(1, 3, H, W)` tensor + `orig_hw`."""
        if isinstance(image, (str, Path)):
            with Image.open(image) as raw:
                orig_w, orig_h = raw.size
                pil_rgb = raw.convert("RGB")
            tensor = self._image_transform(pil_rgb).unsqueeze(0)
            return tensor, (orig_h, orig_w) if original_size is None else original_size

        if isinstance(image, Image.Image):
            orig_w, orig_h = image.size
            tensor = self._image_transform(image.convert("RGB")).unsqueeze(0)
            return tensor, (orig_h, orig_w) if original_size is None else original_size

        if isinstance(image, np.ndarray):
            arr = image
            if arr.ndim == 3 and arr.shape[2] == 1:
                arr = arr[:, :, 0]
            if arr.ndim == 2:
                if arr.dtype != np.uint8:
                    scale = 255.0 if arr.size > 0 and arr.max() <= 1.0 else 1.0
                    arr = np.clip(arr * scale, 0, 255).astype(np.uint8)
                pil_rgb = Image.fromarray(arr).convert("RGB")
            elif arr.ndim == 3 and arr.shape[2] in (3, 4):
                if arr.dtype != np.uint8:
                    scale = 255.0 if arr.size > 0 and arr.max() <= 1.0 else 1.0
                    arr = np.clip(arr * scale, 0, 255).astype(np.uint8)
                pil_rgb = Image.fromarray(arr).convert("RGB")
            else:
                raise ValueError(f"Unsupported numpy image shape: {arr.shape}")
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
    def predict_batch_maps(self, batch_images: torch.Tensor) -> torch.Tensor:
        """Run batched inference on preprocessed `(B, 3, H, W)` tensors, returning `(B, 1, H, W)`."""
        x = batch_images.to(self.device, non_blocking=True)
        return self.model.compute_anomaly_map(x)

    @torch.inference_mode()
    def predict(
        self,
        image: Any,
        original_size: tuple[int, int] | None = None,
    ) -> PredictionResult:
        """Predict Normal/Anomaly status, scalar anomaly score, and aligned anomaly map."""
        x, target_hw = self._prepare_single_input(image, original_size=original_size)
        x = x.to(self.device, non_blocking=True)

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()

        amap_tensor = self.model.compute_anomaly_map(x)
        aligned_map = align_anomaly_map(
            amap_tensor.squeeze(0).squeeze(0),
            target_size=target_hw,
            return_tensor=False,
        )

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        assert isinstance(aligned_map, np.ndarray)
        anomaly_score = float(np.max(aligned_map))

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
            anomaly_map_size=target_hw,
            inference_time_ms=elapsed_ms,
            image_threshold=self.config.thresholds.image_threshold,
            pixel_threshold=self.config.thresholds.pixel_threshold,
        )

    def save(self, artifact_dir: str | Path) -> None:
        """Save `stats.pt` (Gaussian mean, precision, channel indices) and `config.json`."""
        out_dir = Path(artifact_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict_stats(), out_dir / "stats.pt")
        self.config.save_json(out_dir / "config.json")

    @classmethod
    def load(
        cls,
        artifact_dir: str | Path,
        device: str | torch.device | None = None,
    ) -> "PaDiMDetector":
        """Reload `PaDiMDetector` cleanly from a saved `artifact_dir`."""
        in_dir = Path(artifact_dir)
        config = ModelConfig.load_json(in_dir / "config.json")
        payload = torch.load(in_dir / "stats.pt", map_location="cpu", weights_only=True)
        model = PaDiMModel.from_stats_dict(payload)
        return cls(model=model, config=config, device=device)
