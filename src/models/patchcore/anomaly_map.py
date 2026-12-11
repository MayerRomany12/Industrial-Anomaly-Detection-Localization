"""PatchCore image-level anomaly scoring and pixel-level anomaly map generation."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Sequence

import numpy as np
import torch
from scipy.ndimage import gaussian_filter

from src.data.transforms import align_anomaly_map
from src.models.patchcore.feature_extractor import PatchCoreFeatureExtractor
from src.models.patchcore.nearest_neighbor import (
    ChunkedExactNearestNeighbor,
    NearestNeighborConfig,
    _unwrap_memory_tensor,
)

if TYPE_CHECKING:
    from src.models.patchcore.memory_bank import PatchCoreMemoryBank

ScoringMethod = Literal["reweighted_max_patch_distance", "max_patch_distance"]


@dataclass(frozen=True)
class ScoringConfig:
    """Configuration for PatchCore image-level scoring and pixel-level anomaly maps.

    Attributes:
        scoring_method: `"reweighted_max_patch_distance"` (default, Roth et al. CVPR 2022
            Eq. 7) or `"max_patch_distance"` (unweighted maximum 1-NN distance).
        reweight_num_nn: Neighborhood size `b` around the matched memory entry `m*` used
            for Eq. 7 softmax reweighting (`9` default). Gracefully reduces to unweighted
            `s*` if `reweight_num_nn < 2` or memory bank has `< 2` vectors.
        gaussian_sigma: Standard deviation for `scipy.ndimage.gaussian_filter` applied
            to upsampled anomaly maps (`4.0` in standard PatchCore; `0.0` disables).
        interpolation_mode: Spatial upsampling mode (`"bilinear"`, `align_corners=False`,
            matching `src.data.transforms.align_anomaly_map`).
    """

    scoring_method: ScoringMethod = "reweighted_max_patch_distance"
    reweight_num_nn: int = 9
    gaussian_sigma: float = 4.0
    interpolation_mode: Literal["bilinear"] = "bilinear"

    def __post_init__(self) -> None:
        if self.scoring_method not in (
            "reweighted_max_patch_distance",
            "max_patch_distance",
        ):
            raise ValueError(
                f"Unsupported scoring_method '{self.scoring_method}'. "
                "Choose 'reweighted_max_patch_distance' or 'max_patch_distance'."
            )
        if self.reweight_num_nn < 1:
            raise ValueError(f"reweight_num_nn must be >= 1, got {self.reweight_num_nn}.")
        if self.gaussian_sigma < 0.0:
            raise ValueError(
                f"gaussian_sigma must be >= 0.0, got {self.gaussian_sigma}."
            )
        if self.interpolation_mode != "bilinear":
            raise ValueError(
                f"Only 'bilinear' interpolation is supported per shared contract, got {self.interpolation_mode!r}."
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "scoring_method": self.scoring_method,
            "reweight_num_nn": int(self.reweight_num_nn),
            "gaussian_sigma": float(self.gaussian_sigma),
            "interpolation_mode": self.interpolation_mode,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ScoringConfig":
        return cls(
            scoring_method=data.get("scoring_method", "reweighted_max_patch_distance"),
            reweight_num_nn=int(data.get("reweight_num_nn", 9)),
            gaussian_sigma=float(data.get("gaussian_sigma", 4.0)),
            interpolation_mode=data.get("interpolation_mode", "bilinear"),
        )


@dataclass
class PatchCoreInferenceOutput:
    """Batch inference outputs returned by `PatchCoreAnomalyScorer`."""

    image_scores: np.ndarray
    raw_max_scores: np.ndarray
    anomaly_maps: np.ndarray | list[np.ndarray]
    patch_distance_maps: torch.Tensor
    nearest_indices: torch.Tensor
    inference_time_ms: float
    peak_gpu_memory_mb: float


def compute_image_anomaly_scores(
    patch_distances: torch.Tensor,
    nearest_indices: torch.Tensor,
    batch_embeddings: torch.Tensor,
    memory_bank: torch.Tensor,
    scoring_config: ScoringConfig,
    nn_searcher: ChunkedExactNearestNeighbor | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute image-level anomaly scores `(image_scores, raw_max_scores)`.

    Implements Roth et al. (CVPR 2022) Eq. 7 reweighting:
    1. Identify the highest-scoring patch `m_test^*` per image and its 1-NN `m^*` in `M`
       with distance `s^* = ||m_test^* - m^*||_2`.
    2. For `reweighted_max_patch_distance` (`reweight_num_nn >= 2` and `|M| >= 2`), find
       `b = min(reweight_num_nn, |M|)` nearest neighbors `N_b(m^*)` in `M` (ensuring `m^*`
       is placed at index 0), compute Euclidean distances `D` from `m_test^*` to `N_b(m^*)`,
       and scale `s^*` by `(1 - softmax(D)[0])` using numerically stable softmax.
    """
    if patch_distances.ndim != 2 or nearest_indices.ndim != 2:
        raise ValueError(
            "patch_distances and nearest_indices must have shape (B, N_patches)."
        )

    bsz = int(patch_distances.shape[0])
    max_patch_pos = torch.argmax(patch_distances, dim=1)  # (B,)
    batch_idx = torch.arange(bsz, device=patch_distances.device)
    raw_max = patch_distances[batch_idx, max_patch_pos].to(dtype=torch.float32)

    m_total = int(memory_bank.shape[0])
    if (
        scoring_config.scoring_method == "max_patch_distance"
        or scoring_config.reweight_num_nn < 2
        or m_total < 2
    ):
        raw_np = raw_max.detach().cpu().numpy().astype(np.float32, copy=False)
        return raw_np.copy(), raw_np

    # Gather m_test^* (B, D) and matched m^* indices (B,)
    max_test_patches = batch_embeddings[
        torch.arange(bsz, device=batch_embeddings.device),
        max_patch_pos.to(device=batch_embeddings.device),
    ].detach().to(device="cpu", dtype=torch.float32)
    matched_mem_indices = nearest_indices[batch_idx, max_patch_pos].detach().to(device="cpu")

    mem_cpu = memory_bank.detach().to(device="cpu", dtype=torch.float32)
    m_stars = mem_cpu[matched_mem_indices]  # (B, D)

    b_neighbors = min(int(scoring_config.reweight_num_nn), m_total)
    searcher = nn_searcher if nn_searcher is not None else ChunkedExactNearestNeighbor()
    # Query b_neighbors nearest neighbors of m^* inside M
    nb_res = searcher.search(queries=m_stars, memory_bank=mem_cpu, k=b_neighbors)
    nb_indices = nb_res.indices  # (B, b_neighbors)

    reweighted = torch.empty(bsz, dtype=torch.float32)
    raw_max_cpu = raw_max.detach().cpu()

    for idx in range(bsz):
        loc_star = int(matched_mem_indices[idx].item())
        row_nns = nb_indices[idx].tolist()
        # Guarantee loc_star appears at position 0 even if memory_bank contains ties
        if row_nns[0] != loc_star:
            if loc_star in row_nns:
                row_nns.remove(loc_star)
                row_nns.insert(0, loc_star)
            else:
                row_nns = [loc_star] + row_nns[:-1]

        support_vecs = mem_cpu[row_nns]  # (b_neighbors, D)
        q_star = max_test_patches[idx].unsqueeze(0)  # (1, D)
        support_dists = torch.linalg.vector_norm(q_star - support_vecs, ord=2, dim=-1)
        # Ensure exact s^* at index 0 for consistency
        support_dists[0] = raw_max_cpu[idx]

        # Numerically stable softmax weight: 1 - exp(d_0) / sum_j exp(d_j)
        weight = 1.0 - torch.softmax(support_dists, dim=0)[0]
        reweighted[idx] = weight * raw_max_cpu[idx]

    return (
        reweighted.numpy().astype(np.float32, copy=False),
        raw_max_cpu.numpy().astype(np.float32, copy=False),
    )


def _apply_gaussian_smoothing(
    maps: np.ndarray | list[np.ndarray],
    sigma: float,
) -> np.ndarray | list[np.ndarray]:
    if sigma <= 0.0:
        if isinstance(maps, list):
            return [m.astype(np.float32, copy=False) for m in maps]
        return maps.astype(np.float32, copy=False)

    if isinstance(maps, list):
        return [
            gaussian_filter(m.astype(np.float32, copy=False), sigma=sigma).astype(
                np.float32, copy=False
            )
            for m in maps
        ]

    # Batch array (B, H, W): smooth each 2D map independently (never across batch axis)
    smoothed = np.empty_like(maps, dtype=np.float32)
    for i in range(maps.shape[0]):
        smoothed[i] = gaussian_filter(maps[i], sigma=sigma).astype(np.float32, copy=False)
    return smoothed


def generate_anomaly_maps(
    patch_distance_maps: torch.Tensor | np.ndarray,
    target_size: tuple[int, int] | Sequence[tuple[int, int]] | np.ndarray | torch.Tensor,
    gaussian_sigma: float = 4.0,
    smooth_at_size: tuple[int, int] | None = None,
) -> np.ndarray | list[np.ndarray]:
    """Upsample `(B, H_p, W_p)` patch distance maps and apply Gaussian smoothing.

    Uses the shared `align_anomaly_map(..., mode='bilinear', align_corners=False)`
    contract from `src/data/transforms.py` to avoid duplicating interpolation logic.

    When `smooth_at_size` is provided (e.g., `(224, 224)` model input resolution) and
    `target_size` differs (e.g., native `original_size` `(900, 900)`), upsampling +
    Gaussian smoothing (`sigma=4.0`) runs at `smooth_at_size` first (preserving exact
    PatchCore receptive-field smoothing scale) before final bilinear alignment to
    `target_size`.
    """
    if isinstance(patch_distance_maps, np.ndarray):
        dist_tensor = torch.from_numpy(np.ascontiguousarray(patch_distance_maps)).to(
            dtype=torch.float32
        )
    else:
        dist_tensor = patch_distance_maps.detach().to(device="cpu", dtype=torch.float32)

    if dist_tensor.ndim != 3:
        raise ValueError(
            f"patch_distance_maps must have shape (B, H_p, W_p), got {tuple(dist_tensor.shape)}."
        )

    if smooth_at_size is not None:
        intermediate = align_anomaly_map(
            dist_tensor,
            target_size=smooth_at_size,
            return_tensor=False,
        )
        assert isinstance(intermediate, np.ndarray)
        smoothed = _apply_gaussian_smoothing(intermediate, sigma=gaussian_sigma)
        assert isinstance(smoothed, np.ndarray)
        aligned = align_anomaly_map(
            smoothed,
            target_size=target_size,
            return_tensor=False,
        )
        return aligned  # type: ignore[return-value]

    upsampled = align_anomaly_map(
        dist_tensor,
        target_size=target_size,
        return_tensor=False,
    )
    return _apply_gaussian_smoothing(upsampled, sigma=gaussian_sigma)  # type: ignore[arg-type]


class PatchCoreAnomalyScorer:
    """End-to-end Phase 4 PatchCore scoring and anomaly map pipeline.

    Combines `PatchCoreFeatureExtractor`, `PatchCoreMemoryBank` (or tensor),
    `ChunkedExactNearestNeighbor`, and `ScoringConfig`.
    """

    def __init__(
        self,
        feature_extractor: PatchCoreFeatureExtractor,
        memory_bank: torch.Tensor | "PatchCoreMemoryBank",
        nn_config: NearestNeighborConfig | None = None,
        scoring_config: ScoringConfig | None = None,
        device: str | torch.device | None = None,
    ) -> None:
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.feature_extractor = feature_extractor.to(self.device)
        self.feature_extractor.eval()

        # Respect explicit device in NN config if supplied, otherwise match scorer device
        resolved_nn_cfg = nn_config if nn_config is not None else NearestNeighborConfig()
        if resolved_nn_cfg.device is None:
            resolved_nn_cfg = NearestNeighborConfig(
                backend=resolved_nn_cfg.backend,
                query_chunk_size=resolved_nn_cfg.query_chunk_size,
                memory_chunk_size=resolved_nn_cfg.memory_chunk_size,
                device=str(self.device),
                keep_memory_on_cpu=resolved_nn_cfg.keep_memory_on_cpu,
                distance_compute_mode=resolved_nn_cfg.distance_compute_mode,
                refine_top_distances=resolved_nn_cfg.refine_top_distances,
            )
        self.nn_searcher = ChunkedExactNearestNeighbor(resolved_nn_cfg)
        self.scoring_config = scoring_config if scoring_config is not None else ScoringConfig()
        self.memory_bank_tensor = _unwrap_memory_tensor(memory_bank)

    @torch.no_grad()
    def score_embeddings(
        self,
        embeddings: torch.Tensor,
        spatial_shape: tuple[int, int],
        target_size: tuple[int, int] | Sequence[tuple[int, int]] | np.ndarray | torch.Tensor,
        smooth_at_size: tuple[int, int] | None = None,
        measure_memory: bool = False,
    ) -> PatchCoreInferenceOutput:
        """Score pre-extracted `(B, N_patches, D)` embeddings against the memory bank."""
        if embeddings.ndim != 3:
            raise ValueError(
                f"embeddings must have shape (B, N_patches, D), got {tuple(embeddings.shape)}."
            )
        bsz, n_patches, _ = embeddings.shape
        h_p, w_p = spatial_shape
        if h_p * w_p != n_patches:
            raise ValueError(
                f"spatial_shape {spatial_shape} ({h_p * w_p} patches) does not match "
                f"embeddings.shape[1]={n_patches}."
            )

        nn_device = self.nn_searcher.config.resolve_device()
        if measure_memory and nn_device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(nn_device)

        t0 = time.perf_counter()
        patch_dists, nn_inds, nn_res = self.nn_searcher.search_batch(
            batch_embeddings=embeddings,
            memory_bank=self.memory_bank_tensor,
            k=1,
            measure_memory=measure_memory,
        )
        patch_dists_2d = patch_dists.squeeze(-1)  # (B, N_patches)
        nn_inds_2d = nn_inds.squeeze(-1)  # (B, N_patches)

        image_scores, raw_max_scores = compute_image_anomaly_scores(
            patch_distances=patch_dists_2d,
            nearest_indices=nn_inds_2d,
            batch_embeddings=embeddings,
            memory_bank=self.memory_bank_tensor,
            scoring_config=self.scoring_config,
            nn_searcher=self.nn_searcher,
        )

        patch_dist_maps = patch_dists_2d.view(bsz, h_p, w_p)
        anomaly_maps = generate_anomaly_maps(
            patch_distance_maps=patch_dist_maps,
            target_size=target_size,
            gaussian_sigma=self.scoring_config.gaussian_sigma,
            smooth_at_size=smooth_at_size,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return PatchCoreInferenceOutput(
            image_scores=image_scores,
            raw_max_scores=raw_max_scores,
            anomaly_maps=anomaly_maps,
            patch_distance_maps=patch_dist_maps,
            nearest_indices=nn_inds_2d,
            inference_time_ms=elapsed_ms,
            peak_gpu_memory_mb=nn_res.peak_gpu_memory_mb,
        )

    @torch.no_grad()
    def score_batch(
        self,
        images: torch.Tensor,
        target_size: tuple[int, int] | Sequence[tuple[int, int]] | np.ndarray | torch.Tensor | None = None,
        smooth_at_size: tuple[int, int] | None = None,
        measure_memory: bool = False,
    ) -> PatchCoreInferenceOutput:
        """Run full feature extraction, NN search, image scoring, and anomaly map generation."""
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError(
                f"images must have shape (B, 3, H, W), got {tuple(images.shape)}."
            )

        input_hw = (int(images.shape[-2]), int(images.shape[-1]))
        resolved_target = input_hw if target_size is None else target_size
        resolved_smooth_at = (
            input_hw
            if (smooth_at_size is None and target_size is not None)
            else smooth_at_size
        )

        if measure_memory and self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()

        x = images.to(self.device, non_blocking=True)
        feat_out = self.feature_extractor(x)

        out = self.score_embeddings(
            embeddings=feat_out.embeddings,
            spatial_shape=feat_out.spatial_shape,
            target_size=resolved_target,
            smooth_at_size=resolved_smooth_at,
            measure_memory=False,
        )

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            peak_vram_mb = (
                float(torch.cuda.max_memory_allocated(self.device) / (1024**2))
                if measure_memory
                else 0.0
            )
        else:
            peak_vram_mb = 0.0

        total_ms = (time.perf_counter() - t0) * 1000.0
        return PatchCoreInferenceOutput(
            image_scores=out.image_scores,
            raw_max_scores=out.raw_max_scores,
            anomaly_maps=out.anomaly_maps,
            patch_distance_maps=out.patch_distance_maps,
            nearest_indices=out.nearest_indices,
            inference_time_ms=total_ms,
            peak_gpu_memory_mb=peak_vram_mb,
        )
