"""Synchronized geometric config, separated image/mask transforms, and anomaly map alignment."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms import InterpolationMode, v2 as T
from torchvision.transforms import functional as TF

from src.data.constants import DEFAULT_IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD

NormalizationPreset = Literal["imagenet", "zero_one", "minus_one_one", "custom"]


def _normalize_hw(size: int | tuple[int, int], name: str) -> tuple[int, int]:
    """Convert an int or (H, W) pair into a validated positive (H, W) tuple."""
    if isinstance(size, int):
        hw = (size, size)
    elif isinstance(size, (tuple, list)) and len(size) == 2:
        hw = (int(size[0]), int(size[1]))
    else:
        raise ValueError(f"{name} must be a positive int or (H, W) tuple, got: {size!r}")

    if hw[0] <= 0 or hw[1] <= 0:
        raise ValueError(f"{name} dimensions must be positive, got: {hw}")
    return hw


@dataclass(frozen=True)
class GeometricConfig:
    """Sole owner of spatial/geometric preprocessing shared by image and mask transforms.

    Execution order is always deterministic:
        1. `Resize(image_size)`
        2. Optional `CenterCrop(center_crop)` (when `center_crop` is not None)

    Attributes:
        image_size: Resize target `(H, W)` (or int shorthand for square `(S, S)`).
        center_crop: Optional center crop `(crop_H, crop_W)` applied AFTER resize.
            Must satisfy `crop_H <= image_size[0]` and `crop_W <= image_size[1]`.
    """

    image_size: int | tuple[int, int] = DEFAULT_IMAGE_SIZE
    center_crop: int | tuple[int, int] | None = None

    def __post_init__(self) -> None:
        img_hw = _normalize_hw(self.image_size, "image_size")
        object.__setattr__(self, "image_size", img_hw)

        if self.center_crop is not None:
            crop_hw = _normalize_hw(self.center_crop, "center_crop")
            if crop_hw[0] > img_hw[0] or crop_hw[1] > img_hw[1]:
                raise ValueError(
                    f"center_crop {crop_hw} cannot exceed resized image_size {img_hw}."
                )
            object.__setattr__(self, "center_crop", crop_hw)

    @property
    def final_size(self) -> tuple[int, int]:
        """Exact output `(H, W)` spatial dimensions produced for both images and masks."""
        if self.center_crop is not None:
            return self.center_crop  # type: ignore[return-value]
        return self.image_size  # type: ignore[return-value]


class _PhotometricShapeGuard:
    """Apply a user-supplied photometric transform and guard against shape changes.

    IMPORTANT CONTRACT:
    `photometric_transform` MUST perform non-geometric operations only (e.g., color
    jitter, brightness/contrast adjustment, Gaussian blur). Shape-preserving geometric
    transforms (such as random flips or 90-degree rotations) CANNOT be detected by
    spatial shape checks alone, so adhering to the non-geometric contract is mandatory
    to preserve pixel-accurate image/mask alignment. This wrapper serves as an extra
    runtime safety net against accidental Resize/Crop operations.
    """

    def __init__(
        self,
        transform: Callable[[Image.Image], Image.Image],
        expected_hw: tuple[int, int],
    ) -> None:
        self.transform = transform
        self.expected_hw = expected_hw

    def __call__(self, img: Image.Image) -> Image.Image:
        out = self.transform(img)
        if isinstance(out, Image.Image):
            actual_hw = (out.size[1], out.size[0])  # PIL size is (W, H)
        elif isinstance(out, torch.Tensor):
            actual_hw = (int(out.shape[-2]), int(out.shape[-1]))
        else:
            raise TypeError(
                "photometric_transform must return a PIL.Image.Image or torch.Tensor, "
                f"got {type(out).__name__}."
            )

        if actual_hw != self.expected_hw:
            raise ValueError(
                f"photometric_transform changed spatial dimensions from {self.expected_hw} "
                f"to {actual_hw}. Geometric operations must be configured via GeometricConfig."
            )
        return out


class _BinarizeMaskTensor:
    """Convert a grayscale mask PIL image into a strict binary FloatTensor `(1, H, W)`."""

    def __call__(self, mask: Image.Image) -> torch.Tensor:
        gray = mask.convert("L")
        tensor = TF.to_tensor(gray)  # FloatTensor in [0.0, 1.0], shape (1, H, W)
        return (tensor > 0.5).to(dtype=torch.float32)


def binarize_original_mask(mask: Image.Image) -> torch.Tensor:
    """Convert a native-resolution ground-truth PIL mask to grayscale and binarize.

    Always converts explicitly to single-channel grayscale (`"L"`) BEFORE binarizing
    with threshold `> 0.5`, preserving the exact native `(1, orig_H, orig_W)` dimensions.
    """
    gray = mask.convert("L")
    tensor = TF.to_tensor(gray)
    return (tensor > 0.5).to(dtype=torch.float32)


def resolve_normalization_stats(
    normalization: NormalizationPreset = "imagenet",
    mean: Sequence[float] | None = None,
    std: Sequence[float] | None = None,
) -> tuple[tuple[float, float, float] | None, tuple[float, float, float] | None]:
    """Return `(mean, std)` for a normalization preset, or `(None, None)` for `[0, 1]`."""
    if normalization == "imagenet":
        return IMAGENET_MEAN, IMAGENET_STD
    if normalization == "zero_one":
        return None, None
    if normalization == "minus_one_one":
        return (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)
    if normalization == "custom":
        if mean is None or std is None or len(mean) != 3 or len(std) != 3:
            raise ValueError(
                "normalization='custom' requires 3-element `mean` and `std` sequences."
            )
        return (
            (float(mean[0]), float(mean[1]), float(mean[2])),
            (float(std[0]), float(std[1]), float(std[2])),
        )
    raise ValueError(
        f"Unsupported normalization preset '{normalization}'. "
        "Choose from 'imagenet', 'zero_one', 'minus_one_one', or 'custom'."
    )


def build_image_transform(
    geometric: GeometricConfig,
    normalization: NormalizationPreset = "imagenet",
    mean: Sequence[float] | None = None,
    std: Sequence[float] | None = None,
    interpolation: InterpolationMode = InterpolationMode.BILINEAR,
    photometric_transform: Callable[[Image.Image], Image.Image] | None = None,
) -> T.Compose:
    """Build the image-only transform pipeline driven by `GeometricConfig`.

    Strictly separated from `build_mask_transform` so color normalization and
    photometric augmentations are never applied to ground-truth masks.
    """
    ops: list[Callable] = [
        T.Resize(list(geometric.image_size), interpolation=interpolation),
    ]
    if geometric.center_crop is not None:
        ops.append(T.CenterCrop(list(geometric.center_crop)))

    if photometric_transform is not None:
        ops.append(_PhotometricShapeGuard(photometric_transform, geometric.final_size))

    ops.append(TF.to_tensor)

    norm_mean, norm_std = resolve_normalization_stats(normalization, mean=mean, std=std)
    if norm_mean is not None and norm_std is not None:
        ops.append(T.Normalize(mean=list(norm_mean), std=list(norm_std)))

    return T.Compose(ops)


def build_mask_transform(geometric: GeometricConfig) -> T.Compose:
    """Build the mask-only transform pipeline synchronized with `GeometricConfig`.

    Uses `InterpolationMode.NEAREST` exclusively for spatial resizing and applies
    grayscale conversion + strict `{0.0, 1.0}` binarization. Never applies color
    normalization.
    """
    ops: list[Callable] = [
        T.Resize(
            list(geometric.image_size),
            interpolation=InterpolationMode.NEAREST,
        ),
    ]
    if geometric.center_crop is not None:
        ops.append(T.CenterCrop(list(geometric.center_crop)))

    ops.append(_BinarizeMaskTensor())
    return T.Compose(ops)


def _parse_target_sizes(
    target_size: tuple[int, int] | Sequence[tuple[int, int]] | np.ndarray | torch.Tensor,
    batch_size: int | None,
) -> tuple[tuple[int, int] | None, list[tuple[int, int]] | None]:
    """Parse uniform `(H, W)` or per-sample `(B, 2)` target sizes.

    Returns:
        `(uniform_hw, per_sample_hw_list)` where exactly one element is non-None.
    """
    if isinstance(target_size, torch.Tensor):
        arr = target_size.detach().cpu().numpy()
        if arr.ndim == 1 and arr.shape == (2,):
            return _normalize_hw((int(arr[0]), int(arr[1])), "target_size"), None
        if arr.ndim == 2 and arr.shape[1] == 2:
            sizes = [_normalize_hw((int(h), int(w)), "target_size") for h, w in arr]
            if batch_size is not None and len(sizes) != batch_size:
                raise ValueError(
                    f"Number of target sizes ({len(sizes)}) does not match batch size ({batch_size})."
                )
            if len(set(sizes)) == 1:
                return sizes[0], None
            return None, sizes
        raise ValueError(f"Unsupported target_size tensor shape: {tuple(arr.shape)}")

    if isinstance(target_size, np.ndarray):
        if target_size.ndim == 1 and target_size.shape == (2,):
            return _normalize_hw((int(target_size[0]), int(target_size[1])), "target_size"), None
        if target_size.ndim == 2 and target_size.shape[1] == 2:
            sizes = [_normalize_hw((int(h), int(w)), "target_size") for h, w in target_size]
            if batch_size is not None and len(sizes) != batch_size:
                raise ValueError(
                    f"Number of target sizes ({len(sizes)}) does not match batch size ({batch_size})."
                )
            if len(set(sizes)) == 1:
                return sizes[0], None
            return None, sizes
        raise ValueError(f"Unsupported target_size array shape: {target_size.shape}")

    if isinstance(target_size, (tuple, list)):
        if len(target_size) == 2 and all(isinstance(v, (int, np.integer)) for v in target_size):
            return _normalize_hw((int(target_size[0]), int(target_size[1])), "target_size"), None
        if len(target_size) > 0 and all(
            isinstance(item, (tuple, list, np.ndarray, torch.Tensor)) and len(item) == 2
            for item in target_size
        ):
            sizes = [_normalize_hw((int(item[0]), int(item[1])), "target_size") for item in target_size]
            if batch_size is not None and len(sizes) != batch_size:
                raise ValueError(
                    f"Number of target sizes ({len(sizes)}) does not match batch size ({batch_size})."
                )
            if len(set(sizes)) == 1:
                return sizes[0], None
            return None, sizes

    raise ValueError(
        "target_size must be a single (H, W) tuple or a per-sample sequence/array/tensor of shape (B, 2)."
    )


def align_anomaly_map(
    anomaly_map: np.ndarray | torch.Tensor,
    target_size: tuple[int, int] | Sequence[tuple[int, int]] | np.ndarray | torch.Tensor,
    return_tensor: bool = False,
) -> np.ndarray | torch.Tensor | list[np.ndarray] | list[torch.Tensor]:
    """Align continuous anomaly map(s) to target `(H, W)` using bilinear interpolation.

    Always uses `mode="bilinear"` with `align_corners=False` to preserve continuous
    floating-point anomaly score distributions (never nearest-neighbor).

    Args:
        anomaly_map: Continuous anomaly map as `np.ndarray` or `torch.Tensor` with shape:
            - `(H, W)` (single 2D map)
            - `(B, H, W)` (batch of 2D maps)
            - `(B, 1, H, W)` (batch of single-channel maps)
        target_size: Either a single `(target_H, target_W)` pair or per-sample sizes
            of shape `(B, 2)` (e.g., `batch["original_size"]`).
        return_tensor: If `False` (default), returns `np.ndarray` (`dtype=np.float32`,
            or `list[np.ndarray]` when per-sample target sizes differ). If `True`,
            returns `torch.Tensor` (`dtype=torch.float32`, or `list[torch.Tensor]`).

    Returns:
        Aligned anomaly map(s) matching the input rank, or a list of per-sample maps
        when a batch has heterogeneous target dimensions.
    """
    if isinstance(anomaly_map, np.ndarray):
        tensor = torch.from_numpy(np.ascontiguousarray(anomaly_map)).to(dtype=torch.float32)
    elif isinstance(anomaly_map, torch.Tensor):
        tensor = anomaly_map.to(dtype=torch.float32)
    else:
        raise TypeError(
            f"anomaly_map must be np.ndarray or torch.Tensor, got {type(anomaly_map).__name__}."
        )

    orig_ndim = tensor.ndim
    if orig_ndim == 2:
        uniform_hw, per_sample_hw = _parse_target_sizes(target_size, batch_size=1)
        if per_sample_hw is not None:
            uniform_hw = per_sample_hw[0]
        assert uniform_hw is not None
        aligned_4d = F.interpolate(
            tensor.unsqueeze(0).unsqueeze(0),
            size=uniform_hw,
            mode="bilinear",
            align_corners=False,
        )
        out_2d = aligned_4d.squeeze(0).squeeze(0)
        return out_2d if return_tensor else out_2d.detach().cpu().numpy().astype(np.float32, copy=False)

    if orig_ndim == 3:
        batch_size = int(tensor.shape[0])
        tensor_4d = tensor.unsqueeze(1)  # (B, 1, H, W)
        keep_channel_dim = False
    elif orig_ndim == 4:
        if tensor.shape[1] != 1:
            raise ValueError(
                f"4D anomaly_map must have 1 channel at dim=1, got shape {tuple(tensor.shape)}."
            )
        batch_size = int(tensor.shape[0])
        tensor_4d = tensor
        keep_channel_dim = True
    else:
        raise ValueError(
            f"anomaly_map must have 2, 3, or 4 dimensions ((H,W), (B,H,W), or (B,1,H,W)), "
            f"got shape {tuple(tensor.shape)}."
        )

    uniform_hw, per_sample_hw = _parse_target_sizes(target_size, batch_size=batch_size)

    if uniform_hw is not None:
        aligned_4d = F.interpolate(
            tensor_4d,
            size=uniform_hw,
            mode="bilinear",
            align_corners=False,
        )
        out = aligned_4d if keep_channel_dim else aligned_4d.squeeze(1)
        return out if return_tensor else out.detach().cpu().numpy().astype(np.float32, copy=False)

    # Heterogeneous per-sample target sizes -> align each item independently and return a list
    assert per_sample_hw is not None
    outputs: list[np.ndarray] | list[torch.Tensor] = []
    for idx, hw in enumerate(per_sample_hw):
        item_4d = F.interpolate(
            tensor_4d[idx : idx + 1],
            size=hw,
            mode="bilinear",
            align_corners=False,
        )
        item = item_4d.squeeze(0) if keep_channel_dim else item_4d.squeeze(0).squeeze(0)
        if return_tensor:
            outputs.append(item)  # type: ignore[arg-type]
        else:
            outputs.append(item.detach().cpu().numpy().astype(np.float32, copy=False))  # type: ignore[arg-type]
    return outputs
