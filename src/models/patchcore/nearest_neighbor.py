"""Chunked exact nearest-neighbor search for PatchCore inference.

Supports:
- Exact Euclidean nearest-neighbor search in PyTorch (`backend="torch"`) using 2D
  chunking (`query_chunk_size` x `memory_chunk_size`) so the full `(Q, M)` pairwise
  distance matrix is NEVER allocated.
- CPU-backed memory banks (`keep_memory_on_cpu=True`) that stream memory-bank slices
  to the execution device chunk-by-chunk, bounding GPU VRAM on 4 GB cards.
- Optional FAISS (`backend="faiss"`) without making `faiss` a mandatory dependency.
- Exact `torch.linalg.norm` refinement on the winning `(Q, k)` matches when using fast
  matrix-multiply `cdist` (`distance_compute_mode="mm"`), preserving float32
  numerical stability near zero distance (e.g., self-distance `0.0`).
"""

from __future__ import annotations

import importlib.util
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import torch

from src.models.patchcore.coreset import validate_patch_embeddings

if TYPE_CHECKING:
    from src.models.patchcore.memory_bank import PatchCoreMemoryBank

NNBackend = Literal["torch", "faiss"]
DistanceComputeMode = Literal["mm", "exact"]


def is_faiss_available() -> bool:
    """Return True if optional `faiss` package can be imported."""
    return importlib.util.find_spec("faiss") is not None


@dataclass(frozen=True)
class NearestNeighborConfig:
    """Configuration for chunked nearest-neighbor distance calculation.

    Attributes:
        backend: `"torch"` (default, zero extra deps) or `"faiss"` (optional).
        query_chunk_size: Maximum query rows processed per tile.
        memory_chunk_size: Maximum memory-bank rows processed per tile.
        device: Target compute device (`"cpu"`, `"cuda"`, or `None` for auto).
        keep_memory_on_cpu: If `True` (default), keeps the full memory bank on CPU and
            streams `memory_chunk_size` slices to `device` during search to minimize
            persistent VRAM usage.
        distance_compute_mode: `"mm"` (fast `torch.cdist` matrix-multiply path) or
            `"exact"` (`donot_use_mm_for_euclid_dist`, slower but avoids matmul rounding
            on ultra-close neighbors).
        refine_top_distances: Recompute exact `torch.linalg.norm` for the returned
            `(Q, k)` matches (eliminates float32 matmul floor error near zero).
    """

    backend: NNBackend = "torch"
    query_chunk_size: int = 1024
    memory_chunk_size: int = 4096
    device: str | None = None
    keep_memory_on_cpu: bool = True
    distance_compute_mode: DistanceComputeMode = "mm"
    refine_top_distances: bool = True

    def __post_init__(self) -> None:
        if self.backend not in ("torch", "faiss"):
            raise ValueError(
                f"Unsupported NN backend '{self.backend}'. Choose 'torch' or 'faiss'."
            )
        if self.query_chunk_size < 1:
            raise ValueError(
                f"query_chunk_size must be >= 1, got {self.query_chunk_size}."
            )
        if self.memory_chunk_size < 1:
            raise ValueError(
                f"memory_chunk_size must be >= 1, got {self.memory_chunk_size}."
            )
        if self.distance_compute_mode not in ("mm", "exact"):
            raise ValueError(
                f"Unsupported distance_compute_mode '{self.distance_compute_mode}'. "
                "Choose 'mm' or 'exact'."
            )

    def resolve_device(self) -> torch.device:
        if self.device is not None:
            return torch.device(self.device)
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "query_chunk_size": int(self.query_chunk_size),
            "memory_chunk_size": int(self.memory_chunk_size),
            "device": self.device,
            "keep_memory_on_cpu": bool(self.keep_memory_on_cpu),
            "distance_compute_mode": self.distance_compute_mode,
            "refine_top_distances": bool(self.refine_top_distances),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "NearestNeighborConfig":
        return cls(
            backend=data.get("backend", "torch"),
            query_chunk_size=int(data.get("query_chunk_size", 1024)),
            memory_chunk_size=int(data.get("memory_chunk_size", 4096)),
            device=data.get("device"),
            keep_memory_on_cpu=bool(data.get("keep_memory_on_cpu", True)),
            distance_compute_mode=data.get("distance_compute_mode", "mm"),
            refine_top_distances=bool(data.get("refine_top_distances", True)),
        )


@dataclass
class NearestNeighborSearchResult:
    """Nearest-neighbor distances `(Q, k)` and memory-bank indices `(Q, k)`."""

    distances: torch.Tensor
    indices: torch.Tensor
    peak_gpu_memory_mb: float
    duration_ms: float
    backend_used: str


def _unwrap_memory_tensor(memory_bank: torch.Tensor | "PatchCoreMemoryBank") -> torch.Tensor:
    if isinstance(memory_bank, torch.Tensor):
        tensor = memory_bank
    elif hasattr(memory_bank, "tensor"):
        tensor = memory_bank.tensor
    else:
        raise TypeError(
            "memory_bank must be a torch.Tensor or PatchCoreMemoryBank, "
            f"got {type(memory_bank).__name__}."
        )
    return validate_patch_embeddings(tensor)


class ChunkedExactNearestNeighbor:
    """Exact L2 nearest-neighbor search with bounded 2D tile memory."""

    def __init__(self, config: NearestNeighborConfig | None = None) -> None:
        self.config = config if config is not None else NearestNeighborConfig()

    def _cdist_mode(self) -> str:
        if self.config.distance_compute_mode == "exact":
            return "donot_use_mm_for_euclid_dist"
        return "use_mm_for_euclid_dist_if_necessary"

    def _search_torch(
        self,
        queries: torch.Tensor,
        memory: torch.Tensor,
        k: int,
        target_device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        q_total = int(queries.shape[0])
        m_total = int(memory.shape[0])
        q_chunk_sz = self.config.query_chunk_size
        m_chunk_sz = self.config.memory_chunk_size
        cdist_mode = self._cdist_mode()

        if self.config.keep_memory_on_cpu:
            memory_src = memory.detach().to(device="cpu", dtype=torch.float32)
            memory_on_device = False
        else:
            memory_src = memory.detach().to(device=target_device, dtype=torch.float32)
            memory_on_device = True

        out_dists = torch.empty((q_total, k), device="cpu", dtype=torch.float32)
        out_inds = torch.empty((q_total, k), device="cpu", dtype=torch.long)

        for q_start in range(0, q_total, q_chunk_sz):
            q_end = min(q_start + q_chunk_sz, q_total)
            q_len = q_end - q_start
            q_chunk = queries[q_start:q_end].detach().to(
                device=target_device, dtype=torch.float32, non_blocking=False
            )

            best_dists = torch.full(
                (q_len, k), float("inf"), device=target_device, dtype=torch.float32
            )
            best_inds = torch.full((q_len, k), -1, device=target_device, dtype=torch.long)

            for m_start in range(0, m_total, m_chunk_sz):
                m_end = min(m_start + m_chunk_sz, m_total)
                m_len = m_end - m_start
                m_chunk = (
                    memory_src[m_start:m_end]
                    if memory_on_device
                    else memory_src[m_start:m_end].to(
                        device=target_device, dtype=torch.float32, non_blocking=False
                    )
                )

                tile = torch.cdist(
                    q_chunk.unsqueeze(0),
                    m_chunk.unsqueeze(0),
                    p=2.0,
                    compute_mode=cdist_mode,
                ).squeeze(0)

                if k == 1:
                    chunk_min_d, chunk_min_local = tile.min(dim=1)
                    chunk_min_d = chunk_min_d.unsqueeze(1)
                    chunk_min_global = (chunk_min_local + m_start).unsqueeze(1)
                    improve = chunk_min_d < best_dists
                    best_dists = torch.where(improve, chunk_min_d, best_dists)
                    best_inds = torch.where(improve, chunk_min_global, best_inds)
                else:
                    k_tile = min(k, m_len)
                    tile_d, tile_local = torch.topk(tile, k=k_tile, dim=1, largest=False)
                    tile_global = tile_local + m_start

                    merged_d = torch.cat([best_dists, tile_d], dim=1)
                    merged_i = torch.cat([best_inds, tile_global], dim=1)
                    best_dists, pick = torch.topk(merged_d, k=k, dim=1, largest=False)
                    best_inds = torch.gather(merged_i, dim=1, index=pick)

            best_dists_cpu = best_dists.to(device="cpu")
            best_inds_cpu = best_inds.to(device="cpu")

            if self.config.refine_top_distances and self.config.distance_compute_mode == "mm":
                q_cpu = q_chunk.to(device="cpu") if q_chunk.device.type != "cpu" else q_chunk
                m_cpu_ref = memory_src if not memory_on_device else memory.detach().to("cpu", dtype=torch.float32)
                matched = m_cpu_ref[best_inds_cpu]  # (q_len, k, D)
                exact_d = torch.linalg.vector_norm(
                    q_cpu.unsqueeze(1) - matched, ord=2, dim=-1
                )
                if k > 1:
                    exact_d, reorder = torch.sort(exact_d, dim=1)
                    best_inds_cpu = torch.gather(best_inds_cpu, dim=1, index=reorder)
                best_dists_cpu = exact_d

            out_dists[q_start:q_end] = best_dists_cpu
            out_inds[q_start:q_end] = best_inds_cpu

        return out_dists, out_inds

    def _search_faiss(
        self,
        queries: torch.Tensor,
        memory: torch.Tensor,
        k: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not is_faiss_available():
            raise ImportError(
                "FAISS backend was requested, but 'faiss' is not installed. "
                "Use backend='torch' (default) or install faiss-cpu."
            )
        import faiss  # type: ignore[import-not-found]

        m_np = np.ascontiguousarray(memory.detach().cpu().numpy(), dtype=np.float32)
        q_np = np.ascontiguousarray(queries.detach().cpu().numpy(), dtype=np.float32)
        dim = m_np.shape[1]

        index = faiss.IndexFlatL2(dim)
        index.add(m_np)
        sq_dists, inds = index.search(q_np, k)
        dists = np.sqrt(np.maximum(sq_dists, 0.0)).astype(np.float32)
        return torch.from_numpy(dists), torch.from_numpy(inds.astype(np.int64))

    @torch.no_grad()
    def search(
        self,
        queries: torch.Tensor,
        memory_bank: torch.Tensor | "PatchCoreMemoryBank",
        k: int = 1,
        measure_memory: bool = False,
    ) -> NearestNeighborSearchResult:
        """Find `k` exact Euclidean nearest neighbors in `memory_bank` for `(Q, D)` queries."""
        queries = validate_patch_embeddings(queries)
        memory = _unwrap_memory_tensor(memory_bank)

        if queries.shape[1] != memory.shape[1]:
            raise ValueError(
                f"Feature dimension mismatch: queries dim={queries.shape[1]} vs "
                f"memory_bank dim={memory.shape[1]}."
            )
        m_total = int(memory.shape[0])
        if k < 1 or k > m_total:
            raise ValueError(
                f"k must satisfy 1 <= k <= memory_bank size ({m_total}), got {k}."
            )

        target_device = self.config.resolve_device()
        if measure_memory and target_device.type == "cuda" and self.config.backend == "torch":
            torch.cuda.reset_peak_memory_stats(target_device)

        t0 = time.perf_counter()
        if self.config.backend == "faiss":
            distances, indices = self._search_faiss(queries=queries, memory=memory, k=k)
            peak_vram_mb = 0.0
        else:
            distances, indices = self._search_torch(
                queries=queries,
                memory=memory,
                k=k,
                target_device=target_device,
            )
            if target_device.type == "cuda":
                torch.cuda.synchronize(target_device)
                peak_vram_mb = (
                    float(torch.cuda.max_memory_allocated(target_device) / (1024**2))
                    if measure_memory
                    else 0.0
                )
            else:
                peak_vram_mb = 0.0

        duration_ms = (time.perf_counter() - t0) * 1000.0
        return NearestNeighborSearchResult(
            distances=distances,
            indices=indices,
            peak_gpu_memory_mb=peak_vram_mb,
            duration_ms=duration_ms,
            backend_used=self.config.backend,
        )

    @torch.no_grad()
    def search_batch(
        self,
        batch_embeddings: torch.Tensor,
        memory_bank: torch.Tensor | "PatchCoreMemoryBank",
        k: int = 1,
        measure_memory: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, NearestNeighborSearchResult]:
        """Search `(B, N_patches, D)` batch embeddings, returning `(B, N_patches, k)` tensors."""
        if batch_embeddings.ndim != 3:
            raise ValueError(
                f"batch_embeddings must have shape (B, N_patches, D), got {tuple(batch_embeddings.shape)}."
            )
        bsz, n_patches, dim = batch_embeddings.shape
        flat = batch_embeddings.reshape(bsz * n_patches, dim)
        result = self.search(
            queries=flat,
            memory_bank=memory_bank,
            k=k,
            measure_memory=measure_memory,
        )
        return (
            result.distances.view(bsz, n_patches, k),
            result.indices.view(bsz, n_patches, k),
            result,
        )
