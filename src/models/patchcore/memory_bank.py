"""Category-scoped PatchCore memory bank construction and management."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.models.patchcore.coreset import (
    CoresetConfig,
    CoresetSelectionResult,
    CoresetSelector,
    validate_patch_embeddings,
)
from src.models.patchcore.feature_extractor import PatchCoreFeatureExtractor


@dataclass
class MemoryBankMetadata:
    """Telemetry and provenance recorded for a category-specific PatchCore memory bank."""

    category: str
    original_num_patches: int
    selected_num_patches: int
    coreset_ratio: float
    actual_coreset_ratio: float
    feature_dim: int
    selection_method: str
    random_seed: int
    projection_dim: int | None
    selection_duration_s: float
    memory_bytes: int
    memory_mb: float
    original_memory_mb: float
    peak_gpu_memory_mb: float
    num_train_images: int = 0
    spatial_shape: tuple[int, int] | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        if self.spatial_shape is not None:
            payload["spatial_shape"] = list(self.spatial_shape)
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MemoryBankMetadata":
        raw_hw = data.get("spatial_shape")
        spatial = (int(raw_hw[0]), int(raw_hw[1])) if raw_hw is not None else None
        return cls(
            category=str(data["category"]),
            original_num_patches=int(data["original_num_patches"]),
            selected_num_patches=int(data["selected_num_patches"]),
            coreset_ratio=float(data["coreset_ratio"]),
            actual_coreset_ratio=float(data["actual_coreset_ratio"]),
            feature_dim=int(data["feature_dim"]),
            selection_method=str(data["selection_method"]),
            random_seed=int(data["random_seed"]),
            projection_dim=(
                int(data["projection_dim"])
                if data.get("projection_dim") is not None
                else None
            ),
            selection_duration_s=float(data["selection_duration_s"]),
            memory_bytes=int(data["memory_bytes"]),
            memory_mb=float(data["memory_mb"]),
            original_memory_mb=float(data["original_memory_mb"]),
            peak_gpu_memory_mb=float(data.get("peak_gpu_memory_mb", 0.0)),
            num_train_images=int(data.get("num_train_images", 0)),
            spatial_shape=spatial,
        )


class PatchCoreMemoryBank:
    """Category-specific memory bank storing representative normal patch embeddings.

    Guarantees:
    - Scoped strictly to a single MVTec AD category.
    - Stores CPU-backed contiguous `torch.float32` tensor of shape `(K, D)` preserving
      the exact original embedding dimensionality `D`.
    - Accessible as a PyTorch `Tensor` (`.tensor` / `.to(device)`) or NumPy array
      (`.numpy()`) for Phase 4 nearest-neighbor scoring.
    """

    def __init__(
        self,
        category: str,
        embeddings: torch.Tensor | np.ndarray,
        metadata: MemoryBankMetadata,
        selected_indices: torch.Tensor | None = None,
    ) -> None:
        if not category or not str(category).strip():
            raise ValueError("category must be a non-empty string.")
        if metadata.category != category:
            raise ValueError(
                f"MemoryBankMetadata category '{metadata.category}' does not match '{category}'."
            )

        tensor = (
            torch.from_numpy(np.ascontiguousarray(embeddings))
            if isinstance(embeddings, np.ndarray)
            else embeddings
        )
        tensor = validate_patch_embeddings(tensor)
        tensor = tensor.detach().to(device="cpu", dtype=torch.float32).contiguous()

        if int(tensor.shape[0]) != metadata.selected_num_patches:
            raise ValueError(
                f"Embeddings row count ({tensor.shape[0]}) does not match "
                f"metadata.selected_num_patches ({metadata.selected_num_patches})."
            )
        if int(tensor.shape[1]) != metadata.feature_dim:
            raise ValueError(
                f"Embeddings feature dim ({tensor.shape[1]}) does not match "
                f"metadata.feature_dim ({metadata.feature_dim})."
            )

        validated_indices: torch.Tensor | None = None
        if selected_indices is not None:
            if not isinstance(selected_indices, torch.Tensor):
                raise TypeError(
                    f"selected_indices must be a torch.Tensor, got {type(selected_indices).__name__}."
                )
            if selected_indices.ndim != 1 or int(selected_indices.shape[0]) != int(tensor.shape[0]):
                raise ValueError(
                    f"selected_indices must be 1D of length {tensor.shape[0]}, "
                    f"got {tuple(selected_indices.shape)}."
                )
            validated_indices = selected_indices.detach().to(device="cpu", dtype=torch.long).contiguous()

        self.category = str(category)
        self._embeddings = tensor
        self.metadata = metadata
        self.selected_indices = validated_indices

    @property
    def tensor(self) -> torch.Tensor:
        """CPU-backed `(K, D)` float32 memory bank tensor."""
        return self._embeddings

    @property
    def shape(self) -> tuple[int, int]:
        return (int(self._embeddings.shape[0]), int(self._embeddings.shape[1]))

    @property
    def num_patches(self) -> int:
        return int(self._embeddings.shape[0])

    @property
    def feature_dim(self) -> int:
        return int(self._embeddings.shape[1])

    def numpy(self) -> np.ndarray:
        """Return memory bank as a `(K, D)` `np.float32` array."""
        return self._embeddings.numpy()

    def to(self, device: str | torch.device) -> torch.Tensor:
        """Return memory bank tensor on the requested device."""
        return self._embeddings.to(device=device)

    @classmethod
    def from_embeddings(
        cls,
        category: str,
        embeddings: torch.Tensor | np.ndarray,
        coreset_config: CoresetConfig | None = None,
        num_train_images: int = 0,
        spatial_shape: tuple[int, int] | None = None,
    ) -> "PatchCoreMemoryBank":
        """Build a category-specific memory bank from normal `(N, D)` patch embeddings."""
        if not category or not str(category).strip():
            raise ValueError("category must be a non-empty string.")

        tensor = (
            torch.from_numpy(np.ascontiguousarray(embeddings))
            if isinstance(embeddings, np.ndarray)
            else embeddings
        )
        tensor = validate_patch_embeddings(tensor)

        selector = CoresetSelector(coreset_config)
        res: CoresetSelectionResult = selector.select(tensor)

        mem_bytes = int(
            res.selected_embeddings.numel() * res.selected_embeddings.element_size()
        )
        metadata = MemoryBankMetadata(
            category=str(category),
            original_num_patches=res.original_count,
            selected_num_patches=res.selected_count,
            coreset_ratio=res.coreset_ratio_requested,
            actual_coreset_ratio=res.coreset_ratio_actual,
            feature_dim=res.feature_dim,
            selection_method=res.method,
            random_seed=res.seed,
            projection_dim=res.projection_dim_used,
            selection_duration_s=res.duration_s,
            memory_bytes=mem_bytes,
            memory_mb=round(mem_bytes / (1024**2), 6),
            original_memory_mb=round(res.estimated_original_memory_mb, 6),
            peak_gpu_memory_mb=round(res.peak_gpu_memory_mb, 4),
            num_train_images=int(num_train_images),
            spatial_shape=spatial_shape,
        )
        return cls(
            category=str(category),
            embeddings=res.selected_embeddings,
            metadata=metadata,
            selected_indices=res.selected_indices,
        )


class PatchCoreMemoryBankBuilder:
    """Incrementally collect normal-only patch embeddings on CPU and build a memory bank.

    Enforces:
    - Every batch belongs exclusively to `self.category` (never mixes categories).
    - Every sample is normal (`label == 0`) so defective/test samples cannot leak in.
    - Extracted features are immediately moved to CPU after each batch so the full
      dataset's patch matrix never accumulates on GPU VRAM.
    """

    def __init__(
        self,
        category: str,
        feature_extractor: PatchCoreFeatureExtractor,
        coreset_config: CoresetConfig | None = None,
        device: str | torch.device | None = None,
    ) -> None:
        if not category or not str(category).strip():
            raise ValueError("category must be a non-empty string.")
        self.category = str(category)
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.feature_extractor = feature_extractor.to(self.device)
        self.feature_extractor.eval()
        self.coreset_config = coreset_config if coreset_config is not None else CoresetConfig()

        self._cpu_chunks: list[torch.Tensor] = []
        self._num_images: int = 0
        self._spatial_shape: tuple[int, int] | None = None

    def reset(self) -> None:
        self._cpu_chunks.clear()
        self._num_images = 0
        self._spatial_shape = None

    @torch.no_grad()
    def add_batch(
        self,
        images: torch.Tensor,
        labels: torch.Tensor | None = None,
        categories: list[str] | tuple[str, ...] | None = None,
    ) -> None:
        """Extract patch embeddings for one normal batch and append to CPU storage."""
        if labels is not None:
            if (labels != 0).any():
                raise ValueError(
                    "PatchCore memory bank requires normal images only (label == 0); "
                    "received anomalous sample(s)."
                )
        if categories is not None:
            mismatched = [c for c in categories if c != self.category]
            if mismatched:
                raise ValueError(
                    f"Cannot mix categories in memory bank for '{self.category}'; "
                    f"received {sorted(set(mismatched))}."
                )

        x = images.to(self.device, non_blocking=True)
        out = self.feature_extractor(x)
        flat_cpu = out.flattened_embeddings().detach().to(device="cpu", dtype=torch.float32)

        if self._spatial_shape is None:
            self._spatial_shape = out.spatial_shape
        elif self._spatial_shape != out.spatial_shape:
            raise ValueError(
                f"Inconsistent spatial grid shape: expected {self._spatial_shape}, "
                f"got {out.spatial_shape}."
            )

        self._cpu_chunks.append(flat_cpu)
        self._num_images += int(images.shape[0])

    @torch.no_grad()
    def add_dataloader(self, train_loader: DataLoader) -> None:
        """Incrementally ingest all batches from a shared `create_dataloaders()['train']`."""
        for batch in train_loader:
            self.add_batch(
                images=batch["image"],
                labels=batch.get("label"),
                categories=batch.get("category"),
            )

    def build(self, release_collected: bool = True) -> PatchCoreMemoryBank:
        """Consolidate CPU-stored chunks, apply coreset selection, and return memory bank."""
        if not self._cpu_chunks:
            raise ValueError(
                f"No normal patch embeddings collected for category '{self.category}'."
            )
        all_embeddings = (
            self._cpu_chunks[0]
            if len(self._cpu_chunks) == 1
            else torch.cat(self._cpu_chunks, dim=0)
        )
        n_imgs = self._num_images
        spatial = self._spatial_shape
        if release_collected:
            self._cpu_chunks.clear()
        bank = PatchCoreMemoryBank.from_embeddings(
            category=self.category,
            embeddings=all_embeddings,
            coreset_config=self.coreset_config,
            num_train_images=n_imgs,
            spatial_shape=spatial,
        )
        del all_embeddings
        return bank
