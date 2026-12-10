"""Authentic EfficientAD-M (Medium) PyTorch architecture (Batzner et al., WACV 2024).

Components:
- `PDNMedium`: Official Patch Description Network (Medium) with named conv layers
  (`conv1`..`conv6`, `avgpool1`, `avgpool2`) matching Anomalib's official
  `pretrained_teacher_medium.pth` weights (`out_channels=384` for Teacher,
  `out_channels=768` for Student).
- `AutoEncoder`: Official 6-layer conv encoder (`latent_dim=64`) + 8-layer
  bilinear-upsampling conv decoder (`dropout=0.2`, `out_channels=384`).
- `EfficientADModel`: Full Student-Teacher-Autoencoder model applying ImageNet
  normalization ONCE internally (expects `[0, 1]` input tensors from
  `create_dataloaders(..., normalization="zero_one")`), Hard Feature Loss
  (`p_hard=0.999`), Pretraining Penalty Loss, and Quantile Map Normalization
  (`q_a=0.9`, `q_b=0.995`).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.constants import IMAGENET_MEAN, IMAGENET_STD


class PDNMedium(nn.Module):
    """Patch Description Network (Medium) matching official pretrained teacher keys.

    For `padding=False` and input `(B, 3, 256, 256)`, output shape is
    `(B, out_channels, 56, 56)` with an artifact-free 33x33 receptive field.
    """

    def __init__(self, out_channels: int = 384, padding: bool = False) -> None:
        super().__init__()
        pad_mult = 1 if padding else 0
        self.out_channels = out_channels
        self.padding = padding

        self.conv1 = nn.Conv2d(3, 256, kernel_size=4, stride=1, padding=3 * pad_mult)
        self.conv2 = nn.Conv2d(256, 512, kernel_size=4, stride=1, padding=3 * pad_mult)
        self.conv3 = nn.Conv2d(512, 512, kernel_size=1, stride=1, padding=0)
        self.conv4 = nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1 * pad_mult)
        self.conv5 = nn.Conv2d(512, out_channels, kernel_size=4, stride=1, padding=3 * pad_mult)
        self.conv6 = nn.Conv2d(out_channels, out_channels, kernel_size=1, stride=1, padding=0)

        self.avgpool1 = nn.AvgPool2d(kernel_size=2, stride=2, padding=1 * pad_mult)
        self.avgpool2 = nn.AvgPool2d(kernel_size=2, stride=2, padding=1 * pad_mult)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.conv1(x), inplace=True)
        x = self.avgpool1(x)
        x = F.relu(self.conv2(x), inplace=True)
        x = self.avgpool2(x)
        x = F.relu(self.conv3(x), inplace=True)
        x = F.relu(self.conv4(x), inplace=True)
        x = F.relu(self.conv5(x), inplace=True)
        return self.conv6(x)


class AutoEncoder(nn.Module):
    """Official EfficientAD AutoEncoder (`out_channels=384`, `latent_dim=64`).

    Shared across EfficientAD-S and EfficientAD-M in the original paper and Anomalib:
    - 6-layer strided convolutional encoder compressing `(B, 3, 256, 256)` to `(B, 64, 1, 1)`.
    - 8-layer bilinear-upsampling convolutional decoder with `dropout=0.2` reconstructing
      the normalized Teacher feature map `(B, out_channels, H_f, W_f)` (`56x56` when
      `padding=False`, `70x70` when `padding=True` for `256x256` input).
    """

    def __init__(
        self,
        out_channels: int = 384,
        padding: bool = False,
        img_size: tuple[int, int] = (256, 256),
    ) -> None:
        super().__init__()
        self.out_channels = out_channels
        self.padding = padding
        self.img_size = (int(img_size[0]), int(img_size[1]))

        # --- Encoder (6 conv layers -> latent_dim=64) ---
        self.enconv1 = nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1)
        self.enconv2 = nn.Conv2d(32, 32, kernel_size=4, stride=2, padding=1)
        self.enconv3 = nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1)
        self.enconv4 = nn.Conv2d(64, 64, kernel_size=4, stride=2, padding=1)
        self.enconv5 = nn.Conv2d(64, 64, kernel_size=4, stride=2, padding=1)
        self.enconv6 = nn.Conv2d(64, 64, kernel_size=8, stride=1, padding=0)

        # --- Decoder (8 conv layers + bilinear upsampling + dropout=0.2) ---
        self.deconv1 = nn.Conv2d(64, 64, kernel_size=4, stride=1, padding=2)
        self.deconv2 = nn.Conv2d(64, 64, kernel_size=4, stride=1, padding=2)
        self.deconv3 = nn.Conv2d(64, 64, kernel_size=4, stride=1, padding=2)
        self.deconv4 = nn.Conv2d(64, 64, kernel_size=4, stride=1, padding=2)
        self.deconv5 = nn.Conv2d(64, 64, kernel_size=4, stride=1, padding=2)
        self.deconv6 = nn.Conv2d(64, 64, kernel_size=4, stride=1, padding=2)
        self.deconv7 = nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1)
        self.deconv8 = nn.Conv2d(64, out_channels, kernel_size=3, stride=1, padding=1)

        self.dropout1 = nn.Dropout(p=0.2)
        self.dropout2 = nn.Dropout(p=0.2)
        self.dropout3 = nn.Dropout(p=0.2)
        self.dropout4 = nn.Dropout(p=0.2)
        self.dropout5 = nn.Dropout(p=0.2)
        self.dropout6 = nn.Dropout(p=0.2)

        # Official Anomalib spatial upsample targets derived from img_size
        h, w = self.img_size
        self._last_upsample = (
            (int(h / 4) + 6, int(w / 4) + 6) if padding else (int(h / 4) - 8, int(w / 4) - 8)
        )

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.enconv1(x), inplace=True)
        x = F.relu(self.enconv2(x), inplace=True)
        x = F.relu(self.enconv3(x), inplace=True)
        x = F.relu(self.enconv4(x), inplace=True)
        x = F.relu(self.enconv5(x), inplace=True)
        return self.enconv6(x)

    def _decode(self, x: torch.Tensor) -> torch.Tensor:
        h, w = self.img_size
        x = F.interpolate(x, size=(int(h / 64) - 1, int(w / 64) - 1), mode="bilinear", align_corners=False)
        x = F.relu(self.deconv1(x), inplace=True)
        x = self.dropout1(x)

        x = F.interpolate(x, size=(int(h / 32), int(w / 32)), mode="bilinear", align_corners=False)
        x = F.relu(self.deconv2(x), inplace=True)
        x = self.dropout2(x)

        x = F.interpolate(x, size=(int(h / 16) - 1, int(w / 16) - 1), mode="bilinear", align_corners=False)
        x = F.relu(self.deconv3(x), inplace=True)
        x = self.dropout3(x)

        x = F.interpolate(x, size=(int(h / 8), int(w / 8)), mode="bilinear", align_corners=False)
        x = F.relu(self.deconv4(x), inplace=True)
        x = self.dropout4(x)

        x = F.interpolate(x, size=(int(h / 4) - 1, int(w / 4) - 1), mode="bilinear", align_corners=False)
        x = F.relu(self.deconv5(x), inplace=True)
        x = self.dropout5(x)

        x = F.interpolate(x, size=(int(h / 2) - 1, int(w / 2) - 1), mode="bilinear", align_corners=False)
        x = F.relu(self.deconv6(x), inplace=True)
        x = self.dropout6(x)

        x = F.interpolate(x, size=self._last_upsample, mode="bilinear", align_corners=False)
        x = F.relu(self.deconv7(x), inplace=True)
        return self.deconv8(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._decode(self._encode(x))


class EfficientADModel(nn.Module):
    """Complete EfficientAD-M model (Frozen PDN-M Teacher + PDN-M Student + AutoEncoder).

    Expects `[0, 1]` RGB images (`normalization="zero_one"` from `create_dataloaders`)
    and applies ImageNet normalization ONCE internally.
    """

    def __init__(
        self,
        teacher_out_channels: int = 384,
        padding: bool = False,
        pad_maps: bool = True,
        img_size: tuple[int, int] = (256, 256),
        p_hard: float = 0.999,
    ) -> None:
        super().__init__()
        self.teacher_out_channels = teacher_out_channels
        self.padding = padding
        self.pad_maps = pad_maps
        self.img_size = (int(img_size[0]), int(img_size[1]))
        self.p_hard = float(p_hard)

        self.teacher = PDNMedium(out_channels=teacher_out_channels, padding=padding)
        self.student = PDNMedium(out_channels=teacher_out_channels * 2, padding=padding)
        self.ae = AutoEncoder(out_channels=teacher_out_channels, padding=padding, img_size=self.img_size)

        # Freeze Teacher permanently
        for param in self.teacher.parameters():
            param.requires_grad = False
        self.teacher.eval()

        # Internal ImageNet normalization buffers (applied ONCE on [0, 1] inputs)
        self.register_buffer(
            "imagenet_mean",
            torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1),
        )
        self.register_buffer(
            "imagenet_std",
            torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1),
        )

        # Per-channel teacher normalization stats (fitted strictly on train/good)
        self.register_buffer(
            "teacher_mean",
            torch.zeros(1, teacher_out_channels, 1, 1, dtype=torch.float32),
        )
        self.register_buffer(
            "teacher_std",
            torch.ones(1, teacher_out_channels, 1, 1, dtype=torch.float32),
        )

        # Quantile map normalization stats (q_a=0.9, q_b=0.995, fitted strictly on val)
        self.register_buffer("q_st_start", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("q_st_end", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("q_ae_start", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("q_ae_end", torch.tensor(1.0, dtype=torch.float32))

    def train(self, mode: bool = True) -> "EfficientADModel":
        """Override train() so the frozen Teacher always stays in eval() mode."""
        super().train(mode)
        self.teacher.eval()
        return self

    def normalize_image(self, x: torch.Tensor) -> torch.Tensor:
        """Apply single internal ImageNet normalization to `[0, 1]` RGB tensor `(B, 3, H, W)`."""
        return (x - self.imagenet_mean) / self.imagenet_std

    @torch.no_grad()
    def extract_normalized_teacher(self, x_norm: torch.Tensor) -> torch.Tensor:
        """Extract frozen Teacher descriptors normalized by train/good channel stats."""
        teacher_out = self.teacher(x_norm)
        return (teacher_out - self.teacher_mean) / (self.teacher_std + 1e-12)

    def compute_losses(
        self,
        batch_images: torch.Tensor,
        aug_images: torch.Tensor,
        penalty_images: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Compute official EfficientAD-M training losses.

        Args:
            batch_images: Clean normal MVTec training images in `[0, 1]`, shape `(B, 3, H, W)`.
            aug_images: Photometrically augmented normal training images in `[0, 1]`.
            penalty_images: ImageNet/Imagenette out-of-distribution images in `[0, 1]`.

        Returns:
            Dict containing `loss_total`, `loss_hard`, `loss_penalty`, `loss_st`,
            `loss_ae`, and `loss_stae`.
        """
        c = self.teacher_out_channels

        x_norm = self.normalize_image(batch_images)
        x_aug_norm = self.normalize_image(aug_images)
        x_pen_norm = self.normalize_image(penalty_images)

        # 1. Hard Feature Loss (p_hard = 0.999)
        teacher_out = self.extract_normalized_teacher(x_norm)
        student_st = self.student(x_norm)[:, :c]
        distance_st = (teacher_out - student_st) ** 2
        d_hard = torch.quantile(distance_st.float(), q=self.p_hard)
        loss_hard = torch.mean(distance_st[distance_st >= d_hard])

        # 2. Pretraining Penalty Loss (Imagenette)
        student_penalty = self.student(x_pen_norm)[:, :c]
        loss_penalty = torch.mean(student_penalty ** 2)
        loss_st = loss_hard + loss_penalty

        # 3. AutoEncoder & Student-AutoEncoder Losses
        ae_out = self.ae(x_aug_norm)
        teacher_aug = self.extract_normalized_teacher(x_aug_norm)
        student_ae = self.student(x_aug_norm)[:, c:]

        loss_ae = torch.mean((teacher_aug - ae_out) ** 2)
        loss_stae = torch.mean((ae_out - student_ae) ** 2)

        loss_total = loss_st + loss_ae + loss_stae
        return {
            "loss_total": loss_total,
            "loss_hard": loss_hard,
            "loss_penalty": loss_penalty,
            "loss_st": loss_st,
            "loss_ae": loss_ae,
            "loss_stae": loss_stae,
        }

    def compute_validation_loss(self, batch_images: torch.Tensor) -> dict[str, torch.Tensor]:
        """Compute deterministic validation stability loss on `loaders["val"]` (no penalty)."""
        c = self.teacher_out_channels
        x_norm = self.normalize_image(batch_images)
        teacher_out = self.extract_normalized_teacher(x_norm)
        student_out = self.student(x_norm)
        student_st = student_out[:, :c]
        student_ae = student_out[:, c:]
        ae_out = self.ae(x_norm)

        distance_st = (teacher_out - student_st) ** 2
        d_hard = torch.quantile(distance_st.float(), q=self.p_hard)
        loss_hard = torch.mean(distance_st[distance_st >= d_hard])
        loss_ae = torch.mean((teacher_out - ae_out) ** 2)
        loss_stae = torch.mean((ae_out - student_ae) ** 2)
        loss_val = loss_hard + loss_ae + loss_stae
        return {
            "loss_val": loss_val,
            "loss_hard": loss_hard,
            "loss_ae": loss_ae,
            "loss_stae": loss_stae,
        }

    def compute_raw_maps(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return unnormalized valid local `(map_st)` and global `(map_ae)` maps `(B, 1, 56, 56)`."""
        c = self.teacher_out_channels
        x_norm = self.normalize_image(images)

        teacher_out = self.extract_normalized_teacher(x_norm)
        student_out = self.student(x_norm)
        ae_out = self.ae(x_norm)

        student_st = student_out[:, :c]
        student_ae = student_out[:, c:]

        map_st = torch.mean((teacher_out - student_st) ** 2, dim=1, keepdim=True)
        map_ae = torch.mean((ae_out - student_ae) ** 2, dim=1, keepdim=True)
        return map_st, map_ae

    def compute_combined_map(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute quantile-normalized `(map_combined, map_st_norm, map_ae_norm)` in `(B, 1, H_m, W_m)`.

        Uses the official EfficientAD scaling:
            `M_norm = 0.1 * (M - q_a) / (q_b - q_a + 1e-12)`
            `M_combined = 0.5 * M_st_norm + 0.5 * M_ae_norm`
        Pads `(56, 56)` -> `(64, 64)` AFTER quantile normalization when `pad_maps=True`
        so border zeros never distort `q_a`/`q_b` quantiles.
        """
        map_st, map_ae = self.compute_raw_maps(images)
        map_st_norm = 0.1 * (map_st - self.q_st_start) / (self.q_st_end - self.q_st_start + 1e-12)
        map_ae_norm = 0.1 * (map_ae - self.q_ae_start) / (self.q_ae_end - self.q_ae_start + 1e-12)
        if self.pad_maps and not self.padding:
            map_st_norm = F.pad(map_st_norm, (4, 4, 4, 4), value=0.0)
            map_ae_norm = F.pad(map_ae_norm, (4, 4, 4, 4), value=0.0)
        map_combined = 0.5 * map_st_norm + 0.5 * map_ae_norm
        return map_combined, map_st_norm, map_ae_norm
