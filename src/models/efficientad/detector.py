"""Reusable EfficientAD-M detector implementing the shared BaseAnomalyDetector contract."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from src.data.transforms import align_anomaly_map, build_image_transform
from src.models.base import BaseAnomalyDetector, ModelConfig, PredictionResult
from src.models.efficientad.architecture import EfficientADModel

EFFICIENTAD_MODEL_NAME = "efficientad"
EFFICIENTAD_SCORING_METHOD = "max_combined_quantile_normalized_map"


class EfficientADDetector(BaseAnomalyDetector):
    """Inference, checkpoint persistence, and reload wrapper for EfficientAD-M.

    Follows the shared team contract (`src/models/base.py`):
    - Accepts a single image (file path, `PIL.Image.Image`, RGB `np.ndarray`, or `[0, 1]`
      `(3, H, W)` tensor).
    - Reconstructs exact train-time `[0, 1]` preprocessing from `ModelConfig.preprocessing`
      so ImageNet normalization is applied ONCE internally inside `EfficientADModel`.
    - Aligns the continuous combined anomaly map to native `original_size` via
      `align_anomaly_map(..., mode="bilinear", align_corners=False)` (`np.float32`).
    - Computes scalar `anomaly_score = float(np.max(anomaly_map))` (higher = more anomalous).
    - Returns standardized `PredictionResult` ready for Evaluation and FastAPI/UI integration.
    """

    def __init__(
        self,
        model: EfficientADModel,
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

        # Build exact deterministic eval preprocessing from persisted ModelConfig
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
        """Convert supported input image types into a `(1, 3, H, W)` `[0, 1]` tensor + `orig_hw`."""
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
        """Run batched inference on `[0, 1]` `(B, 3, H, W)` tensors, returning `(B, 1, H_m, W_m)` maps."""
        x = batch_images.to(self.device, non_blocking=True)
        combined_map, _, _ = self.model.compute_combined_map(x)
        return combined_map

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

        combined_map, _, _ = self.model.compute_combined_map(x)
        aligned_map = align_anomaly_map(
            combined_map.squeeze(0).squeeze(0),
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
            anomaly_map_size=(int(aligned_map.shape[0]), int(aligned_map.shape[1])),
            inference_time_ms=elapsed_ms,
            image_threshold=self.config.thresholds.image_threshold,
            pixel_threshold=self.config.thresholds.pixel_threshold,
        )

    def save(self, artifact_dir: str | Path) -> None:
        """Save `checkpoint.pt` (weights + teacher/quantile buffers) and `config.json`."""
        out_dir = Path(artifact_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        checkpoint = {
            "model_variant": "efficientad_m",
            "teacher_out_channels": self.model.teacher_out_channels,
            "padding": self.model.padding,
            "pad_maps": self.model.pad_maps,
            "img_size": list(self.model.img_size),
            "p_hard": self.model.p_hard,
            "state_dict": self.model.state_dict(),
        }
        torch.save(checkpoint, out_dir / "checkpoint.pt")
        self.config.save_json(out_dir / "config.json")

    @classmethod
    def load(
        cls,
        artifact_dir: str | Path,
        device: str | torch.device | None = None,
    ) -> "EfficientADDetector":
        """Reload `EfficientADDetector` strictly from saved `checkpoint.pt` and `config.json`."""
        in_dir = Path(artifact_dir)
        config_path = in_dir / "config.json"
        ckpt_path = in_dir / "checkpoint.pt"
        if not config_path.is_file():
            raise FileNotFoundError(f"Missing ModelConfig file: {config_path}")
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Missing checkpoint file: {ckpt_path}")

        config = ModelConfig.load_json(config_path)
        target_device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        ckpt = torch.load(ckpt_path, map_location=target_device, weights_only=True)

        img_size = tuple(int(v) for v in ckpt["img_size"])
        model = EfficientADModel(
            teacher_out_channels=int(ckpt["teacher_out_channels"]),
            padding=bool(ckpt["padding"]),
            pad_maps=bool(ckpt["pad_maps"]),
            img_size=(img_size[0], img_size[1]),
            p_hard=float(ckpt["p_hard"]),
        )
        model.load_state_dict(ckpt["state_dict"], strict=True)
        model.eval()
        return cls(model=model, config=config, device=target_device)
