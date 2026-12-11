"""Pretrained backbone feature extraction and random channel sampling for PaDiM."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import (
    ResNet18_Weights,
    Wide_ResNet50_2_Weights,
    resnet18,
    wide_resnet50_2,
)


@dataclass(frozen=True)
class BackboneSpec:
    """Metadata describing a supported torchvision feature-extraction backbone."""

    builder: Callable[..., nn.Module]
    weights_enum: AnyWeights | None
    layer_channels: dict[str, int]
    default_reduced_dim: int


AnyWeights = object

BACKBONE_REGISTRY: dict[str, BackboneSpec] = {
    "resnet18": BackboneSpec(
        builder=resnet18,
        weights_enum=ResNet18_Weights.IMAGENET1K_V1,
        layer_channels={"layer1": 64, "layer2": 128, "layer3": 256, "layer4": 512},
        default_reduced_dim=100,
    ),
    "wide_resnet50_2": BackboneSpec(
        builder=wide_resnet50_2,
        weights_enum=Wide_ResNet50_2_Weights.IMAGENET1K_V1,
        layer_channels={"layer1": 256, "layer2": 512, "layer3": 1024, "layer4": 2048},
        default_reduced_dim=550,
    ),
}


def sample_channel_indices(
    total_channels: int,
    reduced_dim: int | None,
    seed: int = 42,
) -> torch.Tensor:
    """Deterministically sample a random subset of feature channels for PaDiM.

    Defard et al. (ICPR 2021) demonstrate that random channel selection achieves
    comparable accuracy to PCA while avoiding an expensive PCA projection step
    and reducing per-position covariance size from ``C^2`` to ``d^2``.
    """
    if total_channels <= 0:
        raise ValueError(f"total_channels must be positive, got {total_channels}.")
    if reduced_dim is None or reduced_dim >= total_channels:
        return torch.arange(total_channels, dtype=torch.long)
    if reduced_dim <= 0:
        raise ValueError(f"reduced_dim must be positive, got {reduced_dim}.")

    generator = torch.Generator().manual_seed(int(seed))
    perm = torch.randperm(total_channels, generator=generator, dtype=torch.long)
    selected, _ = torch.sort(perm[: int(reduced_dim)])
    return selected


class PaDiMFeatureExtractor(nn.Module):
    """Frozen multi-scale CNN backbone with forward hooks and channel subsampling.

    Extracts intermediate feature maps from ``layers`` (default ``layer1``,
    ``layer2``, ``layer3`` of ImageNet-pretrained ``resnet18``), upsamples lower-
    resolution maps via nearest-neighbor interpolation to match the highest spatial
    resolution (``layer1``), concatenates them along channels, and applies fixed
    random channel indexing.
    """

    def __init__(
        self,
        backbone_name: str = "resnet18",
        layers: Sequence[str] = ("layer1", "layer2", "layer3"),
        reduced_dim: int | None = 100,
        seed: int = 42,
        pretrained: bool = True,
        channel_indices: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        if backbone_name not in BACKBONE_REGISTRY:
            supported = ", ".join(sorted(BACKBONE_REGISTRY))
            raise ValueError(
                f"Unsupported PaDiM backbone {backbone_name!r}. Supported: {supported}."
            )

        layer_tuple = tuple(layers)
        if not layer_tuple:
            raise ValueError("layers must contain at least one ResNet block name.")

        spec = BACKBONE_REGISTRY[backbone_name]
        for layer_name in layer_tuple:
            if layer_name not in spec.layer_channels:
                raise ValueError(
                    f"Unknown layer {layer_name!r} for backbone {backbone_name!r}. "
                    f"Valid layers: {list(spec.layer_channels)}."
                )

        self.backbone_name = backbone_name
        self.layers = layer_tuple
        self.pretrained = bool(pretrained)
        self.seed = int(seed)
        self.total_channels = sum(spec.layer_channels[name] for name in layer_tuple)

        weights = spec.weights_enum if pretrained else None
        self.backbone: nn.Module = spec.builder(weights=weights)
        self.backbone.eval()
        for param in self.backbone.parameters():
            param.requires_grad_(False)

        if channel_indices is not None:
            idx = channel_indices.to(dtype=torch.long).clone()
        else:
            idx = sample_channel_indices(
                total_channels=self.total_channels,
                reduced_dim=reduced_dim,
                seed=self.seed,
            )
        self.register_buffer("channel_indices", idx)
        self.reduced_dim = int(idx.numel())

        self._hook_outputs: dict[str, torch.Tensor] = {}
        self._hooks: list[torch.utils.hooks.RemovableHandle] = []
        modules = dict(self.backbone.named_modules())
        for layer_name in self.layers:
            module = modules[layer_name]
            handle = module.register_forward_hook(self._make_hook(layer_name))
            self._hooks.append(handle)

    def _make_hook(self, layer_name: str) -> Callable[[nn.Module, tuple[torch.Tensor, ...], torch.Tensor], None]:
        def _hook(_module: nn.Module, _inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
            self._hook_outputs[layer_name] = output

        return _hook

    def train(self, mode: bool = True) -> "PaDiMFeatureExtractor":
        """Keep the pretrained feature-extraction backbone strictly in eval mode."""
        super().train(mode)
        self.backbone.eval()
        return self

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Extract subsampled multi-scale patch embeddings of shape ``(B, d, H_f, W_f)``.

        Args:
            x: ImageNet-normalized input tensor of shape ``(B, 3, H, W)``.
        """
        self._hook_outputs.clear()
        try:
            _ = self.backbone(x)
            ordered_maps = [self._hook_outputs[name] for name in self.layers]
        finally:
            self._hook_outputs.clear()

        target_hw = ordered_maps[0].shape[-2:]
        aligned_maps = [ordered_maps[0]]
        for feat in ordered_maps[1:]:
            if feat.shape[-2:] != target_hw:
                feat = F.interpolate(feat, size=target_hw, mode="nearest")
            aligned_maps.append(feat)

        concatenated = torch.cat(aligned_maps, dim=1)
        return torch.index_select(concatenated, dim=1, index=self.channel_indices)
