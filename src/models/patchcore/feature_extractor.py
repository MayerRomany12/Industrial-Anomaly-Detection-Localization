"""PatchCore neighborhood patch construction, multi-scale alignment, and two-stage embedding.

Implements the official PatchCore feature embedding pipeline (Roth et al., CVPR 2022;
`amazon-science/patchcore-inspection`) as the primary `aggregation_mode="patchcore"`:
1. `PatchMaker`: Unfolds each intermediate feature map `(B, C_l, H_l, W_l)` into local
   `(B * H_l' * W_l', C_l, P, P)` spatial neighborhoods using `nn.Unfold`.
2. Multi-scale patch alignment: Bilinearly interpolates (`align_corners=False`) coarser
   patch grids (e.g. `layer3` at `14x14`) to the finest reference grid (`layer2` at `28x28`).
3. Stage 1 (`Preprocessing` / `MeanMapper`): Independently projects each layer's
   `(N, C_l, P, P)` patch tensor via `F.adaptive_avg_pool1d` to `pretrain_embed_dim`
   (default `1024`), then concatenates across layers -> `(N, L * pretrain_embed_dim)` (`2048`).
4. Stage 2 (`Aggregator`): Pools the concatenated multi-layer patch vector via
   `F.adaptive_avg_pool1d` to `target_embed_dim` (default `1024`) -> `(B, H_ref * W_ref, 1024)`.

Also preserves the lower-memory single-stage `AvgPool2d` approximation as an explicit
configurable option (`aggregation_mode="avgpool_single_stage"`) for controlled
experiments without silently replacing the official methodology.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.patchcore.backbone import (
    DEFAULT_BACKBONE_NAME,
    DEFAULT_FEATURE_LAYERS,
    DEFAULT_WEIGHTS_NAME,
    PatchCoreBackbone,
)

AggregationMode = Literal["patchcore", "avgpool_single_stage"]


@dataclass(frozen=True)
class PatchFeatureConfig:
    """Configurable parameters for PatchCore intermediate feature extraction & embedding.

    Attributes:
        backbone_name: Pretrained backbone identifier (`"wide_resnet50_2"`).
        weights_name: Torchvision weights enum name (e.g. `"IMAGENET1K_V1"`) or `None`
            for offline synthetic unit tests.
        layers: Ordered intermediate layers to extract (`("layer2", "layer3")` default).
        patch_size: Local neighborhood kernel size (`3` in PatchCore).
        patch_stride: Spatial stride for local neighborhood extraction (`1` in PatchCore).
        pretrain_embed_dim: Stage 1 per-layer `MeanMapper` projection dimension (`1024`
            in official `patchcore-inspection`). Used when `aggregation_mode="patchcore"`.
        target_embed_dim: Stage 2 `Aggregator` output dimension per patch (`1024` default).
            Set to `None` to keep the concatenated dimension (`L * pretrain_embed_dim` in
            `"patchcore"` mode, or `sum(C_l)` in `"avgpool_single_stage"` mode).
        aggregation_mode: `"patchcore"` (authentic `PatchMaker` + two-stage `MeanMapper`
            and `Aggregator`) or `"avgpool_single_stage"` (memory-saving `AvgPool2d`
            approximation).
        normalize_embeddings: Whether to L2-normalize each final patch vector.
            Default `False` (original PatchCore uses unnormalized Euclidean L2 distances).
    """

    backbone_name: str = DEFAULT_BACKBONE_NAME
    weights_name: str | None = DEFAULT_WEIGHTS_NAME
    layers: tuple[str, ...] = DEFAULT_FEATURE_LAYERS
    patch_size: int = 3
    patch_stride: int = 1
    pretrain_embed_dim: int = 1024
    target_embed_dim: int | None = 1024
    aggregation_mode: AggregationMode = "patchcore"
    normalize_embeddings: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "layers", tuple(dict.fromkeys(str(l) for l in self.layers)))
        if not self.layers:
            raise ValueError("layers must not be empty.")
        if self.patch_size < 1 or self.patch_size % 2 == 0:
            raise ValueError(
                f"patch_size must be a positive odd integer, got {self.patch_size}."
            )
        if self.patch_stride < 1:
            raise ValueError(f"patch_stride must be >= 1, got {self.patch_stride}.")
        if self.pretrain_embed_dim < 1:
            raise ValueError(
                f"pretrain_embed_dim must be >= 1, got {self.pretrain_embed_dim}."
            )
        if self.target_embed_dim is not None and self.target_embed_dim < 1:
            raise ValueError(
                f"target_embed_dim must be >= 1 or None, got {self.target_embed_dim}."
            )
        if self.aggregation_mode not in ("patchcore", "avgpool_single_stage"):
            raise ValueError(
                f"Unsupported aggregation_mode '{self.aggregation_mode}'. "
                "Choose 'patchcore' or 'avgpool_single_stage'."
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "backbone_name": self.backbone_name,
            "weights_name": self.weights_name,
            "layers": list(self.layers),
            "patch_size": int(self.patch_size),
            "patch_stride": int(self.patch_stride),
            "pretrain_embed_dim": int(self.pretrain_embed_dim),
            "target_embed_dim": (
                int(self.target_embed_dim) if self.target_embed_dim is not None else None
            ),
            "aggregation_mode": self.aggregation_mode,
            "normalize_embeddings": bool(self.normalize_embeddings),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PatchFeatureConfig":
        return cls(
            backbone_name=str(data.get("backbone_name", DEFAULT_BACKBONE_NAME)),
            weights_name=data.get("weights_name", DEFAULT_WEIGHTS_NAME),
            layers=tuple(data.get("layers", DEFAULT_FEATURE_LAYERS)),
            patch_size=int(data.get("patch_size", 3)),
            patch_stride=int(data.get("patch_stride", 1)),
            pretrain_embed_dim=int(data.get("pretrain_embed_dim", 1024)),
            target_embed_dim=(
                int(data["target_embed_dim"])
                if data.get("target_embed_dim") is not None
                else None
            ),
            aggregation_mode=data.get("aggregation_mode", "patchcore"),
            normalize_embeddings=bool(data.get("normalize_embeddings", False)),
        )


class PatchMaker:
    """Local neighborhood patch constructor matching `patchcore-inspection`.

    Uses `nn.Unfold` with symmetric zero-padding `padding=(patch_size - 1) // 2`
    to extract `(B * H_out * W_out, C, patch_size, patch_size)` local patches.
    """

    def __init__(self, patch_size: int = 3, stride: int = 1) -> None:
        if patch_size < 1 or patch_size % 2 == 0:
            raise ValueError(f"patch_size must be a positive odd int, got {patch_size}.")
        if stride < 1:
            raise ValueError(f"stride must be >= 1, got {stride}.")
        self.patch_size = patch_size
        self.stride = stride
        self.padding = (patch_size - 1) // 2
        self.unfolder = nn.Unfold(
            kernel_size=self.patch_size,
            stride=self.stride,
            padding=self.padding,
            dilation=1,
        )

    def patchify(
        self,
        features: torch.Tensor,
        return_spatial_info: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[int, int]]:
        """Convert `(B, C, H, W)` feature maps into `(B * H_out * W_out, C, P, P)` patches."""
        if features.ndim != 4:
            raise ValueError(
                f"Expected 4D feature map (B, C, H, W), got {tuple(features.shape)}."
            )
        bsz, channels, height, width = features.shape
        pad = self.padding
        h_out = (height + 2 * pad - (self.patch_size - 1) - 1) // self.stride + 1
        w_out = (width + 2 * pad - (self.patch_size - 1) - 1) // self.stride + 1

        # (B, C * P * P, H_out * W_out)
        unfolded = self.unfolder(features)
        # -> (B, C, P, P, H_out, W_out) -> (B, H_out, W_out, C, P, P)
        patches = unfolded.view(
            bsz, channels, self.patch_size, self.patch_size, h_out, w_out
        )
        patches = patches.permute(0, 4, 5, 1, 2, 3).contiguous()
        patches = patches.view(bsz * h_out * w_out, channels, self.patch_size, self.patch_size)

        if return_spatial_info:
            return patches, (h_out, w_out)
        return patches


class MeanMapper(nn.Module):
    """Stage 1 per-layer dimensionality mapper (`patchcore.common.MeanMapper`).

    Flattens `(N, C_l, P, P)` into `(N, 1, C_l * P * P)` and applies
    `F.adaptive_avg_pool1d` to produce `(N, pretrain_embed_dim)`.
    """

    def __init__(self, output_dim: int) -> None:
        super().__init__()
        self.output_dim = int(output_dim)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        n_patches = int(features.shape[0])
        flat = features.reshape(n_patches, 1, -1)
        return F.adaptive_avg_pool1d(flat, self.output_dim).squeeze(1)


class PatchPreprocessing(nn.Module):
    """Stage 1 multi-layer projection (`patchcore.common.Preprocessing`).

    Applies an independent `MeanMapper(pretrain_embed_dim)` to each aligned layer's
    patch tensor `(N, C_l, P, P)` and stacks/concatenates outputs to `(N, L, D_pre)`.
    """

    def __init__(self, num_layers: int, output_dim: int) -> None:
        super().__init__()
        self.num_layers = int(num_layers)
        self.output_dim = int(output_dim)
        self.mappers = nn.ModuleList(MeanMapper(self.output_dim) for _ in range(self.num_layers))

    def forward(self, layer_patches: Sequence[torch.Tensor]) -> torch.Tensor:
        if len(layer_patches) != self.num_layers:
            raise ValueError(
                f"Expected {self.num_layers} layer patch tensors, got {len(layer_patches)}."
            )
        mapped = [mapper(feat) for mapper, feat in zip(self.mappers, layer_patches)]
        return torch.stack(mapped, dim=1)  # (N, L, pretrain_embed_dim)


class PatchAggregator(nn.Module):
    """Stage 2 multi-layer patch aggregator (`patchcore.common.Aggregator`).

    Pools `(N, L, pretrain_embed_dim)` along the flattened layer+feature axis via
    `F.adaptive_avg_pool1d` to `(N, target_embed_dim)`.
    """

    def __init__(self, target_dim: int | None) -> None:
        super().__init__()
        self.target_dim = int(target_dim) if target_dim is not None else None

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        n_patches = int(features.shape[0])
        flat = features.reshape(n_patches, 1, -1)
        if self.target_dim is None:
            return flat.squeeze(1)
        return F.adaptive_avg_pool1d(flat, self.target_dim).squeeze(1)


@dataclass
class PatchBatchOutput:
    """Structured output of `PatchCoreFeatureExtractor`.

    Attributes:
        embeddings: Patch embedding vectors of shape `(B, H_ref * W_ref, D)`.
        feature_map: Aligned spatial feature map of shape `(B, D, H_ref, W_ref)`.
        spatial_shape: Reference `(H_ref, W_ref)` spatial grid size.
        layer_shapes: Raw intermediate feature shapes `{layer_name: (B, C_l, H_l, W_l)}`.
        stage_shapes: Recorded tensor shapes across extraction/projection stages.
    """

    embeddings: torch.Tensor
    feature_map: torch.Tensor
    spatial_shape: tuple[int, int]
    layer_shapes: dict[str, tuple[int, ...]]
    stage_shapes: dict[str, Any] = field(default_factory=dict)

    @property
    def batch_size(self) -> int:
        return int(self.embeddings.shape[0])

    @property
    def num_patches_per_image(self) -> int:
        return int(self.embeddings.shape[1])

    @property
    def embedding_dim(self) -> int:
        return int(self.embeddings.shape[2])

    def flattened_embeddings(self) -> torch.Tensor:
        """Return patch embeddings reshaped to `(B * H_ref * W_ref, D)`."""
        return self.embeddings.reshape(-1, self.embedding_dim)


class PatchCoreFeatureExtractor(nn.Module):
    """Extract locally aware, multi-scale aligned PatchCore patch embeddings.

    Expects preprocessed `(B, 3, H, W)` ImageNet-normalized tensors from the shared
    `create_dataloaders(..., normalization="imagenet")` pipeline.

    Primary mode (`aggregation_mode="patchcore"`):
        Follows Roth et al. (CVPR 2022) and `amazon-science/patchcore-inspection`:
        `Backbone -> PatchMaker (Unfold PxP) -> Bilinear Spatial Alignment ->`
        `Stage 1 Per-Layer MeanMapper (pretrain_embed_dim=1024) ->`
        `Stage 2 Aggregator (target_embed_dim=1024)`.

    Alternative mode (`aggregation_mode="avgpool_single_stage"`):
        Memory-saving approximation applying `AvgPool2d` per layer, bilinear alignment,
        channel concatenation, and single-stage `AdaptiveAvgPool1d`. Kept explicitly
        configurable for controlled ablation experiments.
    """

    def __init__(
        self,
        config: PatchFeatureConfig | None = None,
        backbone: PatchCoreBackbone | None = None,
    ) -> None:
        super().__init__()
        self.config = config if config is not None else PatchFeatureConfig()
        self.backbone = (
            backbone
            if backbone is not None
            else PatchCoreBackbone(
                backbone_name=self.config.backbone_name,
                weights_name=self.config.weights_name,
                layers=self.config.layers,
            )
        )
        if tuple(self.backbone.layers) != tuple(self.config.layers):
            raise ValueError(
                f"Backbone layers {self.backbone.layers} do not match config layers "
                f"{self.config.layers}."
            )

        if self.config.aggregation_mode == "patchcore":
            self.patch_maker = PatchMaker(
                patch_size=self.config.patch_size,
                stride=self.config.patch_stride,
            )
            self.preprocessing = PatchPreprocessing(
                num_layers=len(self.config.layers),
                output_dim=self.config.pretrain_embed_dim,
            )
            self.aggregator = PatchAggregator(target_dim=self.config.target_embed_dim)
            self.local_aggregator = None
        else:
            self.patch_maker = None
            self.preprocessing = None
            self.aggregator = PatchAggregator(target_dim=self.config.target_embed_dim)
            if self.config.patch_size > 1 or self.config.patch_stride > 1:
                self.local_aggregator: nn.Module | None = nn.AvgPool2d(
                    kernel_size=self.config.patch_size,
                    stride=self.config.patch_stride,
                    padding=self.config.patch_size // 2,
                )
            else:
                self.local_aggregator = nn.Identity()

        self.eval()

    def train(self, mode: bool = True) -> "PatchCoreFeatureExtractor":
        """Keep feature extractor and its pretrained backbone frozen in eval mode."""
        super().train(False)
        self.backbone.train(False)
        return self

    @staticmethod
    def align_layer_patches(
        patchified_layers: Sequence[torch.Tensor],
        patch_shapes: Sequence[tuple[int, int]],
        batch_size: int,
    ) -> tuple[list[torch.Tensor], tuple[int, int]]:
        """Bilinearly align `(B * H_l * W_l, C_l, P, P)` patch tensors to reference `(H_ref, W_ref)`.

        Matches `patchcore-inspection`'s alignment order: selects the highest-resolution
        patch grid (typically the first layer, e.g. `layer2` `(28, 28)`) and resamples
        coarser grids (e.g. `layer3` `(14, 14)`) with `mode="bilinear", align_corners=False`.
        """
        ref_hw = max(patch_shapes, key=lambda hw: hw[0] * hw[1])
        ref_h, ref_w = ref_hw

        aligned: list[torch.Tensor] = []
        for patches, (h_l, w_l) in zip(patchified_layers, patch_shapes):
            if (h_l, w_l) == ref_hw:
                aligned.append(patches)
                continue

            _, channels, p_h, p_w = patches.shape
            # (B * h_l * w_l, C, P, P) -> (B, h_l, w_l, C, P, P) -> (B, C * P * P, h_l, w_l)
            grid = patches.view(batch_size, h_l, w_l, channels, p_h, p_w)
            grid = grid.permute(0, 3, 4, 5, 1, 2).contiguous()
            grid = grid.view(batch_size, channels * p_h * p_w, h_l, w_l)

            resampled = F.interpolate(
                grid,
                size=(ref_h, ref_w),
                mode="bilinear",
                align_corners=False,
            )
            # (B, C * P * P, ref_h, ref_w) -> (B * ref_h * ref_w, C, P, P)
            resampled = resampled.view(batch_size, channels, p_h, p_w, ref_h, ref_w)
            resampled = resampled.permute(0, 4, 5, 1, 2, 3).contiguous()
            aligned.append(resampled.view(batch_size * ref_h * ref_w, channels, p_h, p_w))

        return aligned, ref_hw

    def _forward_patchcore(
        self,
        raw_features: dict[str, torch.Tensor],
        batch_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[int, int], dict[str, Any]]:
        assert self.patch_maker is not None
        assert self.preprocessing is not None

        patchified: list[torch.Tensor] = []
        patch_shapes: list[tuple[int, int]] = []
        patchified_shapes_meta: dict[str, tuple[int, ...]] = {}

        for layer_name, feat in raw_features.items():
            patches, hw = self.patch_maker.patchify(feat, return_spatial_info=True)
            patchified.append(patches)
            patch_shapes.append(hw)
            patchified_shapes_meta[layer_name] = tuple(int(d) for d in patches.shape)

        aligned_patches, ref_hw = self.align_layer_patches(
            patchified_layers=patchified,
            patch_shapes=patch_shapes,
            batch_size=batch_size,
        )
        aligned_shapes_meta = {
            layer_name: tuple(int(d) for d in p.shape)
            for layer_name, p in zip(raw_features.keys(), aligned_patches)
        }

        # Stage 1: per-layer MeanMapper -> (B * ref_h * ref_w, L, pretrain_embed_dim)
        pretrain_projected = self.preprocessing(aligned_patches)
        pretrain_shape = tuple(int(d) for d in pretrain_projected.shape)

        # Stage 2: Aggregator -> (B * ref_h * ref_w, target_embed_dim)
        aggregated_flat = self.aggregator(pretrain_projected)
        aggregated_shape = tuple(int(d) for d in aggregated_flat.shape)

        if self.config.normalize_embeddings:
            aggregated_flat = F.normalize(aggregated_flat, p=2, dim=-1)

        ref_h, ref_w = ref_hw
        dim = int(aggregated_flat.shape[-1])
        embeddings = aggregated_flat.view(batch_size, ref_h * ref_w, dim)
        feature_map = (
            embeddings.view(batch_size, ref_h, ref_w, dim).permute(0, 3, 1, 2).contiguous()
        )
        stage_shapes = {
            "aggregation_mode": "patchcore",
            "patchified": patchified_shapes_meta,
            "aligned": aligned_shapes_meta,
            "pretrain_projected": pretrain_shape,
            "aggregated_flat": aggregated_shape,
        }
        return embeddings, feature_map, ref_hw, stage_shapes

    def _forward_avgpool_single_stage(
        self,
        raw_features: dict[str, torch.Tensor],
        batch_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[int, int], dict[str, Any]]:
        assert self.local_aggregator is not None
        aggregated = [self.local_aggregator(feat) for feat in raw_features.values()]
        ref_hw = max(
            ((int(f.shape[-2]), int(f.shape[-1])) for f in aggregated),
            key=lambda hw: hw[0] * hw[1],
        )

        aligned: list[torch.Tensor] = []
        for feat in aggregated:
            if (int(feat.shape[-2]), int(feat.shape[-1])) != ref_hw:
                feat = F.interpolate(feat, size=ref_hw, mode="bilinear", align_corners=False)
            aligned.append(feat)

        concatenated = torch.cat(aligned, dim=1)  # (B, C_total, ref_h, ref_w)
        ref_h, ref_w = ref_hw
        c_total = int(concatenated.shape[1])
        tokens = concatenated.permute(0, 2, 3, 1).contiguous().view(batch_size * ref_h * ref_w, c_total)
        projected = self.aggregator(tokens)
        if self.config.normalize_embeddings:
            projected = F.normalize(projected, p=2, dim=-1)

        dim = int(projected.shape[-1])
        embeddings = projected.view(batch_size, ref_h * ref_w, dim)
        feature_map = (
            embeddings.view(batch_size, ref_h, ref_w, dim).permute(0, 3, 1, 2).contiguous()
        )
        stage_shapes = {
            "aggregation_mode": "avgpool_single_stage",
            "concatenated_map": tuple(int(d) for d in concatenated.shape),
            "aggregated_flat": tuple(int(d) for d in projected.shape),
        }
        return embeddings, feature_map, ref_hw, stage_shapes

    @torch.no_grad()
    def forward(self, images: torch.Tensor) -> PatchBatchOutput:
        """Extract PatchCore patch embeddings and aligned feature maps from `(B, 3, H, W)`."""
        self.eval()
        raw_features = self.backbone(images)
        batch_size = int(images.shape[0])
        layer_shapes = {
            name: tuple(int(d) for d in feat.shape) for name, feat in raw_features.items()
        }

        if self.config.aggregation_mode == "patchcore":
            embeddings, feature_map, ref_hw, stage_shapes = self._forward_patchcore(
                raw_features=raw_features,
                batch_size=batch_size,
            )
        else:
            embeddings, feature_map, ref_hw, stage_shapes = self._forward_avgpool_single_stage(
                raw_features=raw_features,
                batch_size=batch_size,
            )

        return PatchBatchOutput(
            embeddings=embeddings,
            feature_map=feature_map,
            spatial_shape=ref_hw,
            layer_shapes=layer_shapes,
            stage_shapes=stage_shapes,
        )

    @torch.no_grad()
    def extract_flattened_patches(
        self, images: torch.Tensor
    ) -> tuple[torch.Tensor, tuple[int, int]]:
        """Convenience helper returning `(B * H_ref * W_ref, D)` patch vectors and `(H_ref, W_ref)`."""
        out = self.forward(images)
        return out.flattened_embeddings(), out.spatial_shape
