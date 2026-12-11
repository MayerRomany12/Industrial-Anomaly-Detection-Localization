"""Coreset subsampling for PatchCore memory bank construction.

Implements both:
- `approx_greedy`: Approximate Greedy k-Center Coreset selection matching
  `amazon-science/patchcore-inspection`'s `ApproximateGreedyCoresetSampler`
  (random anchor initialization + optional Johnson-Lindenstrauss random linear
  projection for distance computation + iterative farthest-point selection).
- `greedy`: Exact Greedy k-Center Coreset selection (`GreedyCoresetSampler`)
  using O(N) running minimum distances updated in chunks instead of an O(N^2)
  pairwise matrix.

Key Guarantee:
    Dimensionality reduction (`projection_dim`) is used ONLY to accelerate
    distance calculations during index selection. The returned `selected_embeddings`
    ALWAYS come directly from the original high-dimensional input tensor.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Literal

import torch

CoresetMethod = Literal["approx_greedy", "greedy"]


@dataclass(frozen=True)
class CoresetConfig:
    """Configuration for PatchCore coreset subsampling.

    Attributes:
        method: `"approx_greedy"` (default, official PatchCore baseline) or `"greedy"`.
        coreset_ratio: Fraction of original patches to retain in `(0.0, 1.0]`.
            Default `0.10` (10% baseline).
        seed: Random seed for starting anchors and distance-projection matrix.
        projection_dim: Optional random linear projection dimension for distance
            computation only (default `128`). Set to `None` to compute distances in
            the original feature space.
        number_of_starting_points: Number of random anchor points used to initialize
            approximate greedy distances (`10` default). Ignored for `"greedy"`.
        selection_device: Device used for distance computations (`"cpu"`, `"cuda"`, or
            `None` to auto-select `"cuda"` when available else `"cpu"`).
        chunk_size: Row batch size used for chunked projection and `cdist` computation
            to bound memory usage.
    """

    method: CoresetMethod = "approx_greedy"
    coreset_ratio: float = 0.10
    seed: int = 42
    projection_dim: int | None = 128
    number_of_starting_points: int = 10
    selection_device: str | None = None
    chunk_size: int = 4096

    def __post_init__(self) -> None:
        if self.method not in ("approx_greedy", "greedy"):
            raise ValueError(
                f"Unsupported coreset method '{self.method}'. Choose 'approx_greedy' or 'greedy'."
            )
        if not math.isfinite(self.coreset_ratio) or not (0.0 < self.coreset_ratio <= 1.0):
            raise ValueError(
                f"coreset_ratio must satisfy 0.0 < coreset_ratio <= 1.0, got {self.coreset_ratio}."
            )
        if self.projection_dim is not None and self.projection_dim < 1:
            raise ValueError(
                f"projection_dim must be >= 1 or None, got {self.projection_dim}."
            )
        if self.number_of_starting_points < 1:
            raise ValueError(
                f"number_of_starting_points must be >= 1, got {self.number_of_starting_points}."
            )
        if self.chunk_size < 1:
            raise ValueError(f"chunk_size must be >= 1, got {self.chunk_size}.")

    def resolve_device(self) -> torch.device:
        if self.selection_device is not None:
            return torch.device(self.selection_device)
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "coreset_ratio": float(self.coreset_ratio),
            "seed": int(self.seed),
            "projection_dim": (
                int(self.projection_dim) if self.projection_dim is not None else None
            ),
            "number_of_starting_points": int(self.number_of_starting_points),
            "selection_device": self.selection_device,
            "chunk_size": int(self.chunk_size),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CoresetConfig":
        return cls(
            method=data.get("method", "approx_greedy"),
            coreset_ratio=float(data.get("coreset_ratio", 0.10)),
            seed=int(data.get("seed", 42)),
            projection_dim=(
                int(data["projection_dim"])
                if data.get("projection_dim") is not None
                else None
            ),
            number_of_starting_points=int(data.get("number_of_starting_points", 10)),
            selection_device=data.get("selection_device"),
            chunk_size=int(data.get("chunk_size", 4096)),
        )


@dataclass
class CoresetSelectionResult:
    """Output and telemetry from `CoresetSelector.select()`."""

    selected_embeddings: torch.Tensor
    selected_indices: torch.Tensor
    original_count: int
    selected_count: int
    coreset_ratio_requested: float
    coreset_ratio_actual: float
    feature_dim: int
    projection_dim_used: int | None
    method: CoresetMethod
    seed: int
    selection_device: str
    duration_s: float
    peak_gpu_memory_mb: float
    estimated_original_memory_mb: float
    estimated_selected_memory_mb: float


def validate_patch_embeddings(features: torch.Tensor) -> torch.Tensor:
    """Validate `(N, D)` floating-point finite patch embedding tensor."""
    if not isinstance(features, torch.Tensor):
        raise TypeError(
            f"features must be a torch.Tensor, got {type(features).__name__}."
        )
    if features.ndim != 2:
        raise ValueError(
            f"features must be a 2D tensor of shape (N, D), got {tuple(features.shape)}."
        )
    if features.shape[0] == 0 or features.shape[1] == 0:
        raise ValueError(
            f"features must be non-empty along both dimensions, got {tuple(features.shape)}."
        )
    if not features.is_floating_point():
        raise TypeError(
            f"features must have a floating-point dtype, got {features.dtype}."
        )
    if not torch.isfinite(features).all():
        raise ValueError("features contain NaN or Inf values.")
    return features


class CoresetSelector:
    """Greedy / Approximate Greedy k-Center Coreset selector with chunked distance search.

    Complexity (N = original patches, D = embedding dim, d = projection_dim or D,
    K = selected coreset count, C = chunk_size, S0 = number_of_starting_points):
    - Time complexity: O(N * D * d) for chunked projection + O(K * N * d) for greedy
      k-center distance updates.
    - Space complexity: O(N * d) for distance-computation features (on selection_device),
      O(C * max(D, d)) transient chunk buffer, and O(N) running minimum distances.
      Never allocates an O(N^2) pairwise distance matrix.
    """

    def __init__(self, config: CoresetConfig | None = None) -> None:
        self.config = config if config is not None else CoresetConfig()

    def _compute_target_count(self, n_total: int) -> int:
        if self.config.coreset_ratio >= 1.0:
            return n_total
        target = int(round(n_total * self.config.coreset_ratio))
        return max(1, min(n_total, target))

    def _prepare_distance_features(
        self,
        features_cpu: torch.Tensor,
        target_device: torch.device,
    ) -> tuple[torch.Tensor, int | None]:
        """Project `features_cpu` in chunks onto `target_device` for distance computation only."""
        n_total, feat_dim = features_cpu.shape
        proj_dim = self.config.projection_dim

        # Skip projection if disabled or if projection_dim >= original feature_dim
        if proj_dim is None or proj_dim >= feat_dim:
            return features_cpu.to(device=target_device, dtype=torch.float32), None

        # Deterministic Johnson-Lindenstrauss Gaussian random projection matrix on CPU -> device
        gen = torch.Generator(device="cpu")
        gen.manual_seed(self.config.seed + 1009)
        scale = 1.0 / math.sqrt(float(proj_dim))
        proj_matrix = torch.randn(
            (feat_dim, proj_dim), generator=gen, dtype=torch.float32
        ) * scale
        proj_matrix = proj_matrix.to(device=target_device)

        dist_features = torch.empty(
            (n_total, proj_dim), device=target_device, dtype=torch.float32
        )
        chunk = self.config.chunk_size
        for start in range(0, n_total, chunk):
            end = min(start + chunk, n_total)
            x_chunk = features_cpu[start:end].to(
                device=target_device, dtype=torch.float32, non_blocking=False
            )
            dist_features[start:end] = x_chunk @ proj_matrix

        return dist_features, proj_dim

    def _chunked_distances_to_anchors(
        self,
        dist_features: torch.Tensor,
        anchors: torch.Tensor,
    ) -> torch.Tensor:
        """Compute Euclidean distances `(N, M)` in chunks of `chunk_size` rows."""
        n_total = int(dist_features.shape[0])
        m_anchors = int(anchors.shape[0])
        out = torch.empty(
            (n_total, m_anchors), device=dist_features.device, dtype=torch.float32
        )
        chunk = self.config.chunk_size
        for start in range(0, n_total, chunk):
            end = min(start + chunk, n_total)
            out[start:end] = torch.cdist(
                dist_features[start:end].unsqueeze(0),
                anchors.unsqueeze(0),
                p=2.0,
            ).squeeze(0)
        return out

    def _chunked_single_anchor_distances_into(
        self,
        dist_features: torch.Tensor,
        norms_sq: torch.Tensor,
        anchor_idx: int,
        out_buf: torch.Tensor,
    ) -> None:
        """Write Euclidean distances from all rows to `dist_features[anchor_idx]` into `out_buf`."""
        n_total = int(dist_features.shape[0])
        anchor = dist_features[anchor_idx]
        anchor_norm = norms_sq[anchor_idx]
        chunk = self.config.chunk_size
        for start in range(0, n_total, chunk):
            end = min(start + chunk, n_total)
            dots = torch.mv(dist_features[start:end], anchor)
            sq = norms_sq[start:end] + anchor_norm - 2.0 * dots
            sq.clamp_min_(0.0)
            torch.sqrt(sq, out=out_buf[start:end])

    @torch.no_grad()
    def select(self, features: torch.Tensor) -> CoresetSelectionResult:
        """Select a representative coreset subset from `(N, D)` normal patch embeddings."""
        features = validate_patch_embeddings(features)
        n_total, feat_dim = int(features.shape[0]), int(features.shape[1])
        target_count = self._compute_target_count(n_total)

        target_device = self.config.resolve_device()
        features_cpu = features.detach().to(device="cpu", dtype=torch.float32).contiguous()

        est_orig_mb = float(features_cpu.numel() * features_cpu.element_size() / (1024**2))

        if target_device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(target_device)

        t_start = time.perf_counter()

        # Identity shortcut when keeping 100% of patches
        if target_count == n_total:
            selected_indices = torch.arange(n_total, dtype=torch.long)
            selected_embeddings = features_cpu.clone()
            duration_s = time.perf_counter() - t_start
            est_sel_mb = float(
                selected_embeddings.numel() * selected_embeddings.element_size() / (1024**2)
            )
            return CoresetSelectionResult(
                selected_embeddings=selected_embeddings,
                selected_indices=selected_indices,
                original_count=n_total,
                selected_count=n_total,
                coreset_ratio_requested=float(self.config.coreset_ratio),
                coreset_ratio_actual=1.0,
                feature_dim=feat_dim,
                projection_dim_used=None,
                method=self.config.method,
                seed=self.config.seed,
                selection_device=str(target_device),
                duration_s=duration_s,
                peak_gpu_memory_mb=0.0,
                estimated_original_memory_mb=est_orig_mb,
                estimated_selected_memory_mb=est_sel_mb,
            )

        dist_features, proj_dim_used = self._prepare_distance_features(
            features_cpu=features_cpu,
            target_device=target_device,
        )
        norms_sq = torch.sum(dist_features * dist_features, dim=1)
        dist_buf = torch.empty(n_total, device=target_device, dtype=torch.float32)

        rng = torch.Generator(device="cpu")
        rng.manual_seed(self.config.seed)

        selected_list: list[int] = []
        selected_mask = torch.zeros(n_total, dtype=torch.bool, device=target_device)

        if self.config.method == "greedy":
            first_idx = int(torch.randint(0, n_total, (1,), generator=rng).item())
            selected_list.append(first_idx)
            selected_mask[first_idx] = True

            min_distances = torch.empty(n_total, device=target_device, dtype=torch.float32)
            self._chunked_single_anchor_distances_into(
                dist_features, norms_sq, first_idx, min_distances
            )
            min_distances[selected_mask] = -1.0
            remaining_steps = target_count - 1
        else:
            # Official PatchCore ApproximateGreedyCoresetSampler initialization:
            # sample `n_start` random anchors and initialize distances to their mean.
            n_start = min(self.config.number_of_starting_points, n_total)
            perm = torch.randperm(n_total, generator=rng)[:n_start]
            start_anchors = dist_features[perm.to(device=target_device)]

            anchor_dists = self._chunked_distances_to_anchors(dist_features, start_anchors)
            min_distances = torch.mean(anchor_dists, dim=1)
            del anchor_dists
            remaining_steps = target_count

        for _ in range(remaining_steps):
            next_idx = int(torch.argmax(min_distances).item())
            selected_list.append(next_idx)
            selected_mask[next_idx] = True

            self._chunked_single_anchor_distances_into(
                dist_features, norms_sq, next_idx, dist_buf
            )
            torch.minimum(min_distances, dist_buf, out=min_distances)
            min_distances[selected_mask] = -1.0

        if target_device.type == "cuda":
            torch.cuda.synchronize(target_device)
            peak_gpu_mb = float(torch.cuda.max_memory_allocated(target_device) / (1024**2))
        else:
            peak_gpu_mb = 0.0

        duration_s = time.perf_counter() - t_start
        selected_indices = torch.tensor(selected_list, dtype=torch.long)
        # Index strictly from the original high-dimensional CPU tensor
        selected_embeddings = features_cpu[selected_indices].contiguous()
        est_sel_mb = float(
            selected_embeddings.numel() * selected_embeddings.element_size() / (1024**2)
        )

        return CoresetSelectionResult(
            selected_embeddings=selected_embeddings,
            selected_indices=selected_indices,
            original_count=n_total,
            selected_count=len(selected_list),
            coreset_ratio_requested=float(self.config.coreset_ratio),
            coreset_ratio_actual=float(len(selected_list) / n_total),
            feature_dim=feat_dim,
            projection_dim_used=proj_dim_used,
            method=self.config.method,
            seed=self.config.seed,
            selection_device=str(target_device),
            duration_s=duration_s,
            peak_gpu_memory_mb=peak_gpu_mb,
            estimated_original_memory_mb=est_orig_mb,
            estimated_selected_memory_mb=est_sel_mb,
        )
