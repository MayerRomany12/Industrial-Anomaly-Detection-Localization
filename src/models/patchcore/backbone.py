"""Pretrained frozen CNN backbone and intermediate feature extraction for PatchCore."""

from __future__ import annotations

from collections import OrderedDict
from typing import Sequence

import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import Wide_ResNet50_2_Weights

SUPPORTED_BACKBONES: tuple[str, ...] = ("wide_resnet50_2",)
DEFAULT_BACKBONE_NAME: str = "wide_resnet50_2"
DEFAULT_WEIGHTS_NAME: str = "IMAGENET1K_V1"
DEFAULT_FEATURE_LAYERS: tuple[str, ...] = ("layer2", "layer3")

_WIDE_RESNET50_2_WEIGHTS_MAP: dict[str, Wide_ResNet50_2_Weights] = {
    "IMAGENET1K_V1": Wide_ResNet50_2_Weights.IMAGENET1K_V1,
    "IMAGENET1K_V2": Wide_ResNet50_2_Weights.IMAGENET1K_V2,
    "DEFAULT": Wide_ResNet50_2_Weights.DEFAULT,
}


def resolve_backbone_weights(
    backbone_name: str = DEFAULT_BACKBONE_NAME,
    weights_name: str | None = DEFAULT_WEIGHTS_NAME,
) -> Wide_ResNet50_2_Weights | None:
    """Resolve an explicit torchvision weights enum from `backbone_name` and `weights_name`.

    Passing `weights_name=None` explicitly disables weight downloading so unit tests
    can run completely offline on synthetic tensors.
    """
    if backbone_name not in SUPPORTED_BACKBONES:
        raise ValueError(
            f"Unsupported backbone '{backbone_name}'. Supported: {SUPPORTED_BACKBONES}."
        )
    if weights_name is None:
        return None
    key = weights_name.upper()
    if key not in _WIDE_RESNET50_2_WEIGHTS_MAP:
        raise ValueError(
            f"Unsupported weights '{weights_name}' for '{backbone_name}'. "
            f"Choose from {tuple(_WIDE_RESNET50_2_WEIGHTS_MAP.keys())} or None."
        )
    return _WIDE_RESNET50_2_WEIGHTS_MAP[key]


def build_backbone_model(
    backbone_name: str = DEFAULT_BACKBONE_NAME,
    weights_name: str | None = DEFAULT_WEIGHTS_NAME,
) -> nn.Module:
    """Instantiate a torchvision backbone with explicit pretrained weight handling."""
    weights = resolve_backbone_weights(backbone_name=backbone_name, weights_name=weights_name)
    if backbone_name == "wide_resnet50_2":
        return models.wide_resnet50_2(weights=weights)
    raise ValueError(f"Unsupported backbone '{backbone_name}'.")


class _EarlyStopForward(Exception):
    """Internal control-flow signal to stop hook-based forward passes after the last target layer."""


class PatchCoreBackbone(nn.Module):
    """Frozen intermediate feature extractor built on pretrained WideResNet50-2.

    Guarantees:
    - All backbone parameters have `requires_grad = False`.
    - Backbone stays permanently in `.eval()` mode (BatchNorm running stats are frozen)
      even if `.train(True)` is called on a parent module.
    - For standard top-level ResNet stages (e.g. `('layer2', 'layer3')`), forward
      execution stops immediately after the last requested layer, skipping `layer4`,
      `avgpool`, and `fc` to save compute and GPU activation memory.
    """

    def __init__(
        self,
        backbone_name: str = DEFAULT_BACKBONE_NAME,
        weights_name: str | None = DEFAULT_WEIGHTS_NAME,
        layers: Sequence[str] = DEFAULT_FEATURE_LAYERS,
        backbone_model: nn.Module | None = None,
    ) -> None:
        super().__init__()
        if backbone_name not in SUPPORTED_BACKBONES:
            raise ValueError(
                f"Unsupported backbone '{backbone_name}'. Supported: {SUPPORTED_BACKBONES}."
            )
        if not layers:
            raise ValueError("layers must be a non-empty sequence of module names.")

        deduped_layers = tuple(dict.fromkeys(str(layer) for layer in layers))
        self.backbone_name = backbone_name
        self.weights_name = weights_name
        self.layers: tuple[str, ...] = deduped_layers

        model = (
            backbone_model
            if backbone_model is not None
            else build_backbone_model(backbone_name=backbone_name, weights_name=weights_name)
        )

        available_modules = dict(model.named_modules())
        missing = [layer for layer in self.layers if layer not in available_modules]
        if missing:
            raise ValueError(
                f"Requested layer(s) {missing} not found in backbone '{backbone_name}'."
            )

        self.backbone: nn.Module = model
        self._freeze_and_eval()

        # Determine if fast top-level convolutional traversal can skip trailing stages (e.g., layer4/fc)
        child_names = [name for name, _ in self.backbone.named_children()]
        non_conv_tail = {"avgpool", "fc"}
        self._use_fast_child_forward = all(
            layer in child_names and layer not in non_conv_tail for layer in self.layers
        )
        if self._use_fast_child_forward:
            layer_set = set(self.layers)
            self._last_child_idx = max(
                idx for idx, name in enumerate(child_names) if name in layer_set
            )
        else:
            self._last_child_idx = -1

    def _freeze_and_eval(self) -> None:
        for param in self.backbone.parameters():
            param.requires_grad_(False)
        self.backbone.eval()

    def train(self, mode: bool = True) -> "PatchCoreBackbone":
        """Keep the pretrained backbone permanently frozen in evaluation mode."""
        super().train(False)
        self.backbone.eval()
        return self

    @torch.no_grad()
    def forward(self, images: torch.Tensor) -> "OrderedDict[str, torch.Tensor]":
        """Extract intermediate feature maps for `images` of shape `(B, 3, H, W)`.

        Returns:
            OrderedDict mapping each requested layer name (in `self.layers` order)
            to a tensor of shape `(B, C_l, H_l, W_l)`.
            For `wide_resnet50_2` and input `(B, 3, 224, 224)`:
            - `layer2`: `(B, 512, 28, 28)`
            - `layer3`: `(B, 1024, 14, 14)`
        """
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError(
                f"Expected input tensor of shape (B, 3, H, W), got {tuple(images.shape)}."
            )

        self.backbone.eval()

        if self._use_fast_child_forward:
            return self._forward_top_level_children(images)
        return self._forward_with_hooks(images)

    def _forward_top_level_children(
        self, images: torch.Tensor
    ) -> "OrderedDict[str, torch.Tensor]":
        collected: dict[str, torch.Tensor] = {}
        target_set = set(self.layers)
        x = images
        for idx, (name, module) in enumerate(self.backbone.named_children()):
            x = module(x)
            if name in target_set:
                collected[name] = x
            if idx >= self._last_child_idx:
                break

        return OrderedDict((layer, collected[layer]) for layer in self.layers)

    def _forward_with_hooks(self, images: torch.Tensor) -> "OrderedDict[str, torch.Tensor]":
        collected: dict[str, torch.Tensor] = {}
        target_set = set(self.layers)
        named_modules = dict(self.backbone.named_modules())
        handles = []

        def _make_hook(layer_name: str):
            def _hook(_module: nn.Module, _inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
                collected[layer_name] = output
                if len(collected) == len(target_set):
                    raise _EarlyStopForward()

            return _hook

        for layer_name in self.layers:
            handles.append(named_modules[layer_name].register_forward_hook(_make_hook(layer_name)))

        try:
            try:
                _ = self.backbone(images)
            except _EarlyStopForward:
                pass
        finally:
            for handle in handles:
                handle.remove()

        return OrderedDict((layer, collected[layer]) for layer in self.layers)
