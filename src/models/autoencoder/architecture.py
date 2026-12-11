"""Convolutional Autoencoder architecture, SSIM+L1 loss, and anomaly map computation."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def create_gaussian_window(
    kernel_size: int,
    sigma: float,
    channels: int = 1,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Create a normalized 2D Gaussian convolution kernel of shape `(channels, 1, K, K)`."""
    if kernel_size <= 0 or kernel_size % 2 == 0:
        raise ValueError(f"kernel_size must be a positive odd integer, got {kernel_size}.")
    if sigma <= 0:
        raise ValueError(f"sigma must be positive, got {sigma}.")

    coords = torch.arange(kernel_size, device=device, dtype=dtype) - (kernel_size - 1) / 2.0
    g1d = torch.exp(-(coords**2) / (2.0 * sigma**2))
    g1d = g1d / g1d.sum()
    g2d = torch.outer(g1d, g1d)
    window = g2d.view(1, 1, kernel_size, kernel_size).expand(channels, 1, kernel_size, kernel_size)
    return window.contiguous()


def _reflect_conv2d(x: torch.Tensor, weight: torch.Tensor, groups: int) -> torch.Tensor:
    """Apply depthwise 2D convolution with reflection padding to avoid border artifacts."""
    pad_h = weight.shape[2] // 2
    pad_w = weight.shape[3] // 2
    x_pad = F.pad(x, (pad_w, pad_w, pad_h, pad_h), mode="reflect")
    return F.conv2d(x_pad, weight, groups=groups)


def compute_ssim_map(
    x: torch.Tensor,
    x_hat: torch.Tensor,
    window: torch.Tensor | None = None,
    window_size: int = 11,
    sigma: float = 1.5,
    data_range: float = 1.0,
) -> torch.Tensor:
    """Compute differentiable per-pixel, per-channel SSIM map in `[-1, 1]` (typically `[0, 1]`).

    Uses reflection padding so image boundaries do not suffer from artificial dark-border
    reconstruction errors.
    """
    if x.shape != x_hat.shape:
        raise ValueError(f"x and x_hat must have identical shape, got {x.shape} vs {x_hat.shape}.")

    # Run SSIM statistics in float32 for numerical stability under CUDA AMP
    x_f = x.float()
    xh_f = x_hat.float()
    channels = x_f.shape[1]

    if window is None or window.device != x_f.device or window.shape[0] != channels:
        window = create_gaussian_window(
            kernel_size=window_size,
            sigma=sigma,
            channels=channels,
            device=x_f.device,
            dtype=torch.float32,
        )
    else:
        window = window.to(device=x_f.device, dtype=torch.float32)

    mu_x = _reflect_conv2d(x_f, window, groups=channels)
    mu_xh = _reflect_conv2d(xh_f, window, groups=channels)

    mu_x_sq = mu_x * mu_x
    mu_xh_sq = mu_xh * mu_xh
    mu_x_xh = mu_x * mu_xh

    sigma_x_sq = (_reflect_conv2d(x_f * x_f, window, groups=channels) - mu_x_sq).clamp(min=0.0)
    sigma_xh_sq = (_reflect_conv2d(xh_f * xh_f, window, groups=channels) - mu_xh_sq).clamp(min=0.0)
    sigma_x_xh = _reflect_conv2d(x_f * xh_f, window, groups=channels) - mu_x_xh

    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2

    numerator = (2.0 * mu_x_xh + c1) * (2.0 * sigma_x_xh + c2)
    denominator = (mu_x_sq + mu_xh_sq + c1) * (sigma_x_sq + sigma_xh_sq + c2)
    return (numerator / (denominator + 1e-8)).clamp(-1.0, 1.0)


def compute_image_anomaly_score(
    anomaly_map: np.ndarray,
    topk_ratio: float = 0.005,
) -> float:
    """Aggregate a 2D pixel-level anomaly map into a scalar image-level anomaly score.

    Directionality guarantee: higher `anomaly_score` ALWAYS indicates stronger anomaly.
    - `topk_ratio <= 0.0`: exact spatial maximum `np.max(anomaly_map)`.
    - `0.0 < topk_ratio < 1.0`: mean of the top `k = max(1, round(H*W*topk_ratio))` pixels,
      capturing localized defects while suppressing isolated single-pixel noise.
    - `topk_ratio >= 1.0`: global spatial mean `np.mean(anomaly_map)`.
    """
    flat = np.asarray(anomaly_map, dtype=np.float32).ravel()
    if flat.size == 0:
        raise ValueError("anomaly_map must not be empty.")
    if topk_ratio <= 0.0:
        return float(np.max(flat))
    if topk_ratio >= 1.0:
        return float(np.mean(flat))

    k = max(1, int(round(flat.size * float(topk_ratio))))
    if k >= flat.size:
        return float(np.mean(flat))
    top_vals = np.partition(flat, flat.size - k)[-k:]
    return float(np.mean(top_vals))


class _DownBlock(nn.Module):
    """Strided downsampling conv block (`H/2, W/2`) followed by a 3x3 refinement conv."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class _UpBlock(nn.Module):
    """Bilinear upsampling (`2H, 2W`) + two 3x3 convs (avoids checkerboard artifacts)."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ConvAutoencoder(nn.Module):
    """Bottleneck Convolutional Autoencoder for Unsupervised Industrial Anomaly Detection.

    Architecture design choices:
    - True 5-stage downsampling encoder (`256 -> 128 -> 64 -> 32 -> 16 -> 8`) with NO
      shallow UNet skip connections so anomalous regions cannot copy directly to the output.
    - Compact spatial bottleneck (`latent_channels x (H/32) x (W/32)`, e.g. `64 x 8 x 8`
      for 48x compression on `256 x 256 x 3` inputs) with optional spatial dropout during
      training to regularize small normal-only datasets.
    - 5-stage bilinear-upsampling decoder ending with `Sigmoid()` to reconstruct `[0, 1]`
      RGB images cleanly without transposed-convolution checkerboard artifacts.
    """

    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 32,
        latent_channels: int = 64,
        dropout: float = 0.1,
        ssim_window_size: int = 11,
        ssim_sigma: float = 1.5,
        smooth_kernel_size: int = 15,
        smooth_sigma: float = 3.0,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.base_channels = int(base_channels)
        self.latent_channels = int(latent_channels)
        self.dropout = float(dropout)
        self.ssim_window_size = int(ssim_window_size)
        self.ssim_sigma = float(ssim_sigma)
        self.smooth_kernel_size = int(smooth_kernel_size)
        self.smooth_sigma = float(smooth_sigma)

        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4
        c4 = base_channels * 8
        c5 = base_channels * 16

        self.encoder = nn.Sequential(
            _DownBlock(in_channels, c1),  # 1/2
            _DownBlock(c1, c2),           # 1/4
            _DownBlock(c2, c3),           # 1/8
            _DownBlock(c3, c4),           # 1/16
            nn.Conv2d(c4, c5, kernel_size=4, stride=2, padding=1, bias=False),  # 1/32
            nn.BatchNorm2d(c5),
            nn.LeakyReLU(0.2, inplace=True),
        )

        self.to_latent = nn.Sequential(
            nn.Conv2d(c5, latent_channels, kernel_size=1, stride=1, padding=0, bias=True),
            nn.Dropout2d(p=dropout) if dropout > 0.0 else nn.Identity(),
        )
        self.from_latent = nn.Sequential(
            nn.Conv2d(latent_channels, c5, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(c5),
            nn.LeakyReLU(0.2, inplace=True),
        )

        self.decoder = nn.Sequential(
            _UpBlock(c5, c4),  # 1/16
            _UpBlock(c4, c3),  # 1/8
            _UpBlock(c3, c2),  # 1/4
            _UpBlock(c2, c1),  # 1/2
            _UpBlock(c1, c1),  # 1/1
            nn.Conv2d(c1, in_channels, kernel_size=3, stride=1, padding=1),
            nn.Sigmoid(),
        )

        # Register fixed Gaussian windows as non-persistent buffers? Keep persistent=False so
        # checkpoints remain clean and deterministic across reloads.
        self.register_buffer(
            "ssim_window",
            create_gaussian_window(ssim_window_size, ssim_sigma, channels=in_channels),
            persistent=False,
        )
        self.register_buffer(
            "smooth_window",
            create_gaussian_window(smooth_kernel_size, smooth_sigma, channels=1),
            persistent=False,
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, a=0.2, nonlinearity="leaky_relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode `(B, 3, H, W)` input images into the compact latent tensor."""
        return self.to_latent(self.encoder(x))

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode latent tensor back into reconstructed `(B, 3, H, W)` `[0, 1]` images."""
        return self.decoder(self.from_latent(z))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Reconstruct input image tensor `(B, 3, H, W)` in `[0, 1]`."""
        if x.shape[-2] % 32 != 0 or x.shape[-1] % 32 != 0:
            raise ValueError(
                f"Input height and width must be divisible by 32, got shape {tuple(x.shape)}."
            )
        return self.decode(self.encode(x))

    def compute_losses(
        self,
        x: torch.Tensor,
        x_hat: torch.Tensor,
        l1_weight: float = 0.5,
        ssim_weight: float = 0.5,
    ) -> dict[str, torch.Tensor]:
        """Compute combined L1 + (1 - SSIM) reconstruction loss alongside diagnostic MSE."""
        x_f = x.float()
        xh_f = x_hat.float()
        loss_l1 = F.l1_loss(xh_f, x_f)
        loss_mse = F.mse_loss(xh_f, x_f)
        ssim_map = compute_ssim_map(
            x_f,
            xh_f,
            window=self.ssim_window,
            window_size=self.ssim_window_size,
            sigma=self.ssim_sigma,
        )
        loss_ssim = (1.0 - ssim_map).clamp(min=0.0).mean()
        loss_total = float(l1_weight) * loss_l1 + float(ssim_weight) * loss_ssim
        return {
            "loss_total": loss_total,
            "loss_l1": loss_l1,
            "loss_mse": loss_mse,
            "loss_ssim": loss_ssim,
        }

    def compute_anomaly_map(
        self,
        x: torch.Tensor,
        x_hat: torch.Tensor | None = None,
        l1_weight: float = 0.5,
        ssim_weight: float = 0.5,
        apply_smoothing: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute continuous `(B, 1, H, W)` pixel-level anomaly map and reconstruction.

        Higher pixel values ALWAYS indicate stronger reconstruction discrepancy (anomaly).
        """
        if x_hat is None:
            x_hat = self.forward(x)

        x_f = x.float()
        xh_f = x_hat.float()

        # Per-pixel channel-averaged L1 error in [0, 1]
        l1_map = torch.abs(x_f - xh_f).mean(dim=1, keepdim=True)

        # Per-pixel structural dissimilarity (1 - SSIM) in [0, 1]
        ssim_map = compute_ssim_map(
            x_f,
            xh_f,
            window=self.ssim_window,
            window_size=self.ssim_window_size,
            sigma=self.ssim_sigma,
        )
        ssim_err = ((1.0 - ssim_map) * 0.5).clamp(min=0.0, max=1.0).mean(dim=1, keepdim=True)

        raw_map = float(l1_weight) * l1_map + float(ssim_weight) * ssim_err

        if apply_smoothing and self.smooth_kernel_size > 1:
            smooth_w = self.smooth_window.to(device=raw_map.device, dtype=torch.float32)
            anomaly_map = _reflect_conv2d(raw_map, smooth_w, groups=1).clamp(min=0.0)
        else:
            anomaly_map = raw_map.clamp(min=0.0)

        return anomaly_map, xh_f

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
