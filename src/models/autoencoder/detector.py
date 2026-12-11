"""Reusable Autoencoder anomaly detector implementing the shared BaseAnomalyDetector contract."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from src.data.transforms import align_anomaly_map, build_image_transform
from src.models.autoencoder.architecture import ConvAutoencoder, compute_image_anomaly_score
from src.models.base import BaseAnomalyDetector, ModelConfig, PredictionResult

AUTOENCODER_MODEL_NAME = "autoencoder"
AUTOENCODER_SCORING_METHOD = "topk_smoothed_l1_ssim_reconstruction_error"


class AutoencoderDetector(BaseAnomalyDetector):
    """Inference, reconstruction, checkpoint persistence, and reload wrapper for ConvAutoencoder.

    Implements the shared team contract (`src/models/base.py`):
    - Accepts a single image (file path, `PIL.Image.Image`, `np.ndarray`, or `[0, 1]`
      `(3, H, W)` / `(1, 3, H, W)` `torch.Tensor`).
    - Reconstructs exact train-time preprocessing from persisted `ModelConfig.preprocessing`.
    - Computes the smoothed `L1 + (1 - SSIM)` reconstruction error map and aligns it to
      native `original_size` via `align_anomaly_map(..., mode="bilinear", align_corners=False)`.
    - Aggregates the aligned map into a scalar `anomaly_score` using `topk_ratio` pooling
      (higher ALWAYS = stronger anomaly).
    - Classifies `"Normal"` vs `"Anomaly"` via the calibrated per-category `ThresholdConfig`.
    - Returns standardized `PredictionResult` ready for Evaluation and FastAPI/Streamlit apps.
    """

    def __init__(
        self,
        model: ConvAutoencoder,
        config: ModelConfig,
        l1_weight: float = 0.5,
        ssim_weight: float = 0.5,
        topk_ratio: float = 0.005,
        apply_smoothing: bool = True,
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
        self.l1_weight = float(l1_weight)
        self.ssim_weight = float(ssim_weight)
        self.topk_ratio = float(topk_ratio)
        self.apply_smoothing = bool(apply_smoothing)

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
        """Convert supported input image types into a `(1, 3, H, W)` tensor + `(orig_H, orig_W)`."""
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
        """Run batched inference on `[0, 1]` `(B, 3, H, W)` tensors, returning `(B, 1, H, W)` maps."""
        x = batch_images.to(self.device, non_blocking=True)
        anomaly_map, _ = self.model.compute_anomaly_map(
            x,
            l1_weight=self.l1_weight,
            ssim_weight=self.ssim_weight,
            apply_smoothing=self.apply_smoothing,
        )
        return anomaly_map

    @torch.inference_mode()
    def reconstruct(
        self,
        image: Any,
        original_size: tuple[int, int] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return `(input_rgb, reconstructed_rgb)` as `(H, W, 3)` float32 arrays in `[0, 1]`."""
        x, _ = self._prepare_single_input(image, original_size=original_size)
        x = x.to(self.device, non_blocking=True)
        x_hat = self.model(x).clamp(0.0, 1.0)
        inp_np = x.squeeze(0).permute(1, 2, 0).detach().cpu().numpy().astype(np.float32)
        rec_np = x_hat.squeeze(0).permute(1, 2, 0).detach().cpu().numpy().astype(np.float32)
        return inp_np, rec_np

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

        anomaly_map, _ = self.model.compute_anomaly_map(
            x,
            l1_weight=self.l1_weight,
            ssim_weight=self.ssim_weight,
            apply_smoothing=self.apply_smoothing,
        )
        aligned_map = align_anomaly_map(
            anomaly_map.squeeze(0).squeeze(0),
            target_size=target_hw,
            return_tensor=False,
        )

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        assert isinstance(aligned_map, np.ndarray)
        anomaly_score = compute_image_anomaly_score(aligned_map, topk_ratio=self.topk_ratio)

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
        """Save `checkpoint.pt` (architecture + weights + scoring params) and `config.json`."""
        out_dir = Path(artifact_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        checkpoint = {
            "model_variant": "conv_autoencoder",
            "in_channels": self.model.in_channels,
            "base_channels": self.model.base_channels,
            "latent_channels": self.model.latent_channels,
            "dropout": self.model.dropout,
            "ssim_window_size": self.model.ssim_window_size,
            "ssim_sigma": self.model.ssim_sigma,
            "smooth_kernel_size": self.model.smooth_kernel_size,
            "smooth_sigma": self.model.smooth_sigma,
            "l1_weight": self.l1_weight,
            "ssim_weight": self.ssim_weight,
            "topk_ratio": self.topk_ratio,
            "apply_smoothing": self.apply_smoothing,
            "state_dict": self.model.state_dict(),
        }
        torch.save(checkpoint, out_dir / "checkpoint.pt")
        self.config.save_json(out_dir / "config.json")

    @classmethod
    def load(
        cls,
        artifact_dir: str | Path,
        device: str | torch.device | None = None,
    ) -> "AutoencoderDetector":
        """Reload `AutoencoderDetector` strictly from saved `checkpoint.pt` and `config.json`."""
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

        model = ConvAutoencoder(
            in_channels=int(ckpt["in_channels"]),
            base_channels=int(ckpt["base_channels"]),
            latent_channels=int(ckpt["latent_channels"]),
            dropout=float(ckpt["dropout"]),
            ssim_window_size=int(ckpt["ssim_window_size"]),
            ssim_sigma=float(ckpt["ssim_sigma"]),
            smooth_kernel_size=int(ckpt["smooth_kernel_size"]),
            smooth_sigma=float(ckpt["smooth_sigma"]),
        )
        model.load_state_dict(ckpt["state_dict"], strict=True)
        model.eval()

        return cls(
            model=model,
            config=config,
            l1_weight=float(ckpt["l1_weight"]),
            ssim_weight=float(ckpt["ssim_weight"]),
            topk_ratio=float(ckpt["topk_ratio"]),
            apply_smoothing=bool(ckpt["apply_smoothing"]),
            device=target_device,
        )


def predict_image(
    image: Any,
    artifact_dir: str | Path,
    device: str | torch.device | None = None,
    original_size: tuple[int, int] | None = None,
) -> PredictionResult:
    """Convenience one-call function to reload a saved checkpoint and run `predict()`."""
    detector = AutoencoderDetector.load(artifact_dir=artifact_dir, device=device)
    return detector.predict(image, original_size=original_size)
