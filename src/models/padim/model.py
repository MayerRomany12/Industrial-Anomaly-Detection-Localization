"""Core PaDiM statistical modeling, Mahalanobis scoring, and anomaly map post-processing."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Iterable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.constants import DEFAULT_IMAGE_SIZE, DEFAULT_SEED, DEFAULT_VAL_RATIO
from src.models.padim.feature_extractor import PaDiMFeatureExtractor


@dataclass
class PaDiMConfig:
    """Hyperparameters and data-pipeline settings for per-category PaDiM fitting."""

    backbone: str = "resnet18"
    layers: tuple[str, ...] = ("layer1", "layer2", "layer3")
    reduced_dim: int = 100
    eps: float = 0.01
    gaussian_sigma: float = 4.0
    image_size: tuple[int, int] = DEFAULT_IMAGE_SIZE
    center_crop: tuple[int, int] | None = None
    batch_size: int = 32
    eval_batch_size: int = 32
    val_ratio: float = DEFAULT_VAL_RATIO
    seed: int = DEFAULT_SEED
    target_fpr: float = 0.05
    pixel_target_fpr: float = 0.01
    pretrained: bool = True

    def to_hyperparameters_dict(self) -> dict[str, Any]:
        """Return JSON-serializable hyperparameter dictionary for `ModelConfig`."""
        data = asdict(self)
        data["layers"] = list(self.layers)
        data["image_size"] = list(self.image_size)
        data["center_crop"] = list(self.center_crop) if self.center_crop is not None else None
        return data


def _build_gaussian_kernel_1d(sigma: float) -> torch.Tensor:
    """Build a normalized 1D Gaussian kernel matching `scipy.ndimage` truncate=4.0."""
    if sigma <= 0:
        raise ValueError(f"gaussian_sigma must be positive, got {sigma}.")
    radius = max(1, int(round(4.0 * sigma)))
    coords = torch.arange(-radius, radius + 1, dtype=torch.float32)
    kernel = torch.exp(-0.5 * (coords / float(sigma)) ** 2)
    return kernel / kernel.sum()


class PaDiMModel(nn.Module):
    """Patch Distribution Modeling (PaDiM) for industrial anomaly detection & localization.

    At each spatial patch location ``p in {1, ..., H_f * W_f}``, PaDiM models the
    normal training embedding distribution as a multivariate Gaussian
    ``N(mu_p, Sigma_p)`` regularized with ``eps * I``. At inference time, it computes
    the per-patch Mahalanobis distance, bilinearly upsamples the spatial distance grid
    to the model's input resolution, and applies 2D Gaussian smoothing (``sigma=4.0``).
    """

    def __init__(
        self,
        backbone: str = "resnet18",
        layers: Sequence[str] = ("layer1", "layer2", "layer3"),
        reduced_dim: int = 100,
        eps: float = 0.01,
        gaussian_sigma: float = 4.0,
        seed: int = DEFAULT_SEED,
        pretrained: bool = True,
        channel_indices: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        if eps <= 0:
            raise ValueError(f"Regularization eps must be positive, got {eps}.")

        self.extractor = PaDiMFeatureExtractor(
            backbone_name=backbone,
            layers=layers,
            reduced_dim=reduced_dim,
            seed=seed,
            pretrained=pretrained,
            channel_indices=channel_indices,
        )
        self.eps = float(eps)
        self.gaussian_sigma = float(gaussian_sigma)

        # Registered buffers populated during `fit(...)` or `load(...)`
        self.register_buffer("mean", torch.empty(0, dtype=torch.float32))
        self.register_buffer("inv_covariance", torch.empty(0, dtype=torch.float32))
        self.register_buffer("feature_map_hw", torch.zeros(2, dtype=torch.long))
        self.register_buffer("num_train_samples", torch.zeros(1, dtype=torch.long))

        kernel_1d = _build_gaussian_kernel_1d(self.gaussian_sigma)
        self.register_buffer("gaussian_kernel_1d", kernel_1d)

    @property
    def is_fitted(self) -> bool:
        """Whether per-position Gaussian mean and precision matrices have been fitted."""
        return self.mean.numel() > 0 and self.inv_covariance.numel() > 0

    def train(self, mode: bool = True) -> "PaDiMModel":
        super().train(mode)
        self.extractor.eval()
        return self

    @torch.no_grad()
    def fit_from_batches(
        self,
        batches: Iterable[dict[str, Any] | torch.Tensor],
        device: torch.device | str | None = None,
    ) -> dict[str, Any]:
        """Estimate per-position Gaussian mean & precision matrices in streaming float64.

        Using running first and second moments ``sum(x)`` and ``sum(x x^T)`` keeps
        peak memory independent of dataset size ``N`` while maintaining ``float64``
        numerical precision for covariance inversion.
        """
        target_device = torch.device(device) if device is not None else self.extractor.channel_indices.device
        self.to(target_device)
        self.eval()

        sum_x: torch.Tensor | None = None
        sum_xx: torch.Tensor | None = None
        n_samples = 0
        feat_hw: tuple[int, int] | None = None

        for item in batches:
            x = item["image"] if isinstance(item, dict) else item
            x = x.to(target_device, non_blocking=True)
            feats = self.extractor(x)  # (B, d, H_f, W_f)
            b, d, h_f, w_f = feats.shape
            n_pos = h_f * w_f

            if feat_hw is None:
                feat_hw = (h_f, w_f)
                sum_x = torch.zeros((n_pos, d), dtype=torch.float64, device=target_device)
                sum_xx = torch.zeros((n_pos, d, d), dtype=torch.float64, device=target_device)
            elif feat_hw != (h_f, w_f):
                raise ValueError(
                    f"Inconsistent feature map spatial size: expected {feat_hw}, got {(h_f, w_f)}."
                )

            assert sum_x is not None and sum_xx is not None
            # Reshape to (N_pos, B, d) in float64 for batched outer-product accumulation
            flat = feats.reshape(b, d, n_pos).permute(2, 0, 1).to(dtype=torch.float64)
            sum_x += flat.sum(dim=1)
            sum_xx += torch.bmm(flat.transpose(1, 2), flat)
            n_samples += b

        if n_samples < 2 or sum_x is None or sum_xx is None or feat_hw is None:
            raise ValueError(
                f"PaDiM requires at least 2 normal training images to estimate covariance, got {n_samples}."
            )

        d = sum_x.shape[1]
        n_pos = sum_x.shape[0]
        mean = sum_x / float(n_samples)  # (N_pos, d)
        mean_outer = torch.bmm(mean.unsqueeze(2), mean.unsqueeze(1))  # (N_pos, d, d)
        cov = (sum_xx - float(n_samples) * mean_outer) / float(n_samples - 1)

        # Symmetrize and add diagonal shrinkage eps * I for strict positive definiteness
        cov = 0.5 * (cov + cov.transpose(-1, -2))
        eye = torch.eye(d, dtype=torch.float64, device=target_device).unsqueeze(0)
        cov_reg = cov + self.eps * eye

        chol = torch.linalg.cholesky(cov_reg)
        inv_cov = torch.cholesky_inverse(chol)
        inv_cov = 0.5 * (inv_cov + inv_cov.transpose(-1, -2))

        self.mean = mean.to(dtype=torch.float32).contiguous()
        self.inv_covariance = inv_cov.to(dtype=torch.float32).contiguous()
        self.feature_map_hw = torch.tensor(feat_hw, dtype=torch.long, device=target_device)
        self.num_train_samples = torch.tensor([n_samples], dtype=torch.long, device=target_device)

        return {
            "num_train_samples": n_samples,
            "num_positions": n_pos,
            "feature_map_hw": feat_hw,
            "reduced_dim": d,
        }

    def _gaussian_smooth(self, score_map: torch.Tensor) -> torch.Tensor:
        """Apply separable 2D Gaussian smoothing with reflect padding on ``(B, 1, H, W)``."""
        k = self.gaussian_kernel_1d.to(device=score_map.device, dtype=score_map.dtype)
        pad = k.numel() // 2
        if pad == 0:
            return score_map

        # If input is smaller than reflect pad, clamp to valid reflect limit via replicate
        pad_mode = "reflect" if (score_map.shape[-1] > pad and score_map.shape[-2] > pad) else "replicate"
        k_h = k.view(1, 1, 1, -1)
        k_v = k.view(1, 1, -1, 1)

        out = F.pad(score_map, (pad, pad, 0, 0), mode=pad_mode)
        out = F.conv2d(out, k_h)
        out = F.pad(out, (0, 0, pad, pad), mode=pad_mode)
        out = F.conv2d(out, k_v)
        return out

    @torch.no_grad()
    def compute_raw_distance_map(self, x: torch.Tensor) -> torch.Tensor:
        """Compute un-upsampled spatial Mahalanobis distance map ``(B, 1, H_f, W_f)``."""
        if not self.is_fitted:
            raise RuntimeError("PaDiMModel has not been fitted or loaded with Gaussian statistics.")

        feats = self.extractor(x)  # (B, d, H_f, W_f)
        b, d, h_f, w_f = feats.shape
        expected_hw = (int(self.feature_map_hw[0].item()), int(self.feature_map_hw[1].item()))
        if (h_f, w_f) != expected_hw:
            raise ValueError(
                f"Feature map spatial shape {(h_f, w_f)} does not match fitted shape {expected_hw}. "
                "Ensure input images use the exact fitted preprocessing resolution."
            )

        n_pos = h_f * w_f
        feats_flat = feats.reshape(b, d, n_pos).permute(0, 2, 1)  # (B, N_pos, d)
        delta = feats_flat - self.mean.unsqueeze(0)  # (B, N_pos, d)

        # Quadratic form: (x - mu)^T Sigma^{-1} (x - mu) per spatial position
        dist_sq = torch.einsum("bpd,pdq,bpq->bp", delta, self.inv_covariance, delta)
        dist = torch.sqrt(dist_sq.clamp(min=0.0))
        return dist.reshape(b, 1, h_f, w_f)

    @torch.no_grad()
    def compute_anomaly_map(self, x: torch.Tensor) -> torch.Tensor:
        """Compute bilinearly upsampled, Gaussian-smoothed anomaly map ``(B, 1, H, W)``."""
        raw_dist = self.compute_raw_distance_map(x)
        upsampled = F.interpolate(
            raw_dist,
            size=x.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        return self._gaussian_smooth(upsampled)

    def state_dict_stats(self) -> dict[str, Any]:
        """Serialize fitted Gaussian statistics and extractor metadata cleanly."""
        if not self.is_fitted:
            raise RuntimeError("Cannot export statistics before fitting PaDiMModel.")
        payload: dict[str, Any] = {
            "backbone": self.extractor.backbone_name,
            "layers": list(self.extractor.layers),
            "reduced_dim": self.extractor.reduced_dim,
            "seed": self.extractor.seed,
            "pretrained": self.extractor.pretrained,
            "eps": self.eps,
            "gaussian_sigma": self.gaussian_sigma,
            "channel_indices": self.extractor.channel_indices.detach().cpu(),
            "mean": self.mean.detach().cpu(),
            "inv_covariance": self.inv_covariance.detach().cpu(),
            "feature_map_hw": self.feature_map_hw.detach().cpu(),
            "num_train_samples": self.num_train_samples.detach().cpu(),
        }
        # Include backbone state_dict only when unpretrained (for offline deterministic unit tests)
        if not self.extractor.pretrained:
            payload["backbone_state_dict"] = {
                k: v.detach().cpu() for k, v in self.extractor.backbone.state_dict().items()
            }
        return payload

    @classmethod
    def from_stats_dict(cls, payload: dict[str, Any]) -> "PaDiMModel":
        """Reconstruct a fitted `PaDiMModel` from an exported `state_dict_stats()` payload."""
        model = cls(
            backbone=str(payload["backbone"]),
            layers=tuple(payload["layers"]),
            reduced_dim=int(payload["reduced_dim"]),
            eps=float(payload["eps"]),
            gaussian_sigma=float(payload["gaussian_sigma"]),
            seed=int(payload["seed"]),
            pretrained=bool(payload.get("pretrained", True)),
            channel_indices=payload["channel_indices"],
        )
        if "backbone_state_dict" in payload:
            model.extractor.backbone.load_state_dict(payload["backbone_state_dict"], strict=True)
        model.mean = payload["mean"].to(dtype=torch.float32)
        model.inv_covariance = payload["inv_covariance"].to(dtype=torch.float32)
        model.feature_map_hw = payload["feature_map_hw"].to(dtype=torch.long)
        model.num_train_samples = payload["num_train_samples"].to(dtype=torch.long)
        model.eval()
        return model
