"""Environment-configurable settings for the FastAPI backend."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent


def _resolve_path(env_var: str, default_rel: str) -> Path:
    raw = os.environ.get(env_var)
    if raw and raw.strip():
        p = Path(raw.strip())
        return p if p.is_absolute() else (REPO_ROOT / p).resolve()
    return (REPO_ROOT / default_rel).resolve()


def _resolve_device() -> str:
    raw = os.environ.get("ANOMALY_DEVICE", "auto").strip().lower()
    if raw in ("cpu", "cuda"):
        if raw == "cuda" and not torch.cuda.is_available():
            return "cpu"
        return raw
    return "cuda" if torch.cuda.is_available() else "cpu"


def _resolve_cors_origins() -> list[str]:
    raw = os.environ.get("CORS_ORIGINS", "")
    if raw.strip():
        return [o.strip() for o in raw.split(",") if o.strip()]
    return [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:8501",
        "http://127.0.0.1:8501",
    ]


@dataclass
class BackendSettings:
    """Central runtime configuration for the FastAPI inference & evaluation service."""

    repo_root: Path = REPO_ROOT
    artifacts_root: Path = field(default_factory=lambda: _resolve_path("ARTIFACTS_ROOT", "artifacts"))
    eval_results_dir: Path = field(
        default_factory=lambda: _resolve_path("EVAL_RESULTS_DIR", "results/evaluation")
    )
    eval_summary_md: Path = field(
        default_factory=lambda: _resolve_path(
            "EVAL_SUMMARY_MD", "docs/Evaluation_Comparison_Summary.md"
        )
    )
    mvtec_root: Path = field(
        default_factory=lambda: _resolve_path("MVTEC_ROOT", "mvtec_anomaly_detection")
    )
    device: str = field(default_factory=_resolve_device)
    model_cache_size: int = field(
        default_factory=lambda: max(1, int(os.environ.get("MODEL_CACHE_SIZE", "2")))
    )
    max_upload_bytes: int = field(
        default_factory=lambda: int(os.environ.get("MAX_UPLOAD_BYTES", str(20 * 1024 * 1024)))
    )
    max_batch_files: int = field(
        default_factory=lambda: int(os.environ.get("MAX_BATCH_FILES", "32"))
    )
    hf_assets_repo: str | None = field(
        default_factory=lambda: (os.environ.get("HF_ASSETS_REPO", "").strip() or None)
    )
    hf_token: str | None = field(
        default_factory=lambda: (os.environ.get("HF_TOKEN", "").strip() or None)
    )
    cors_origins: list[str] = field(default_factory=_resolve_cors_origins)


def load_settings() -> BackendSettings:
    """Build a fresh `BackendSettings` instance from current environment variables."""
    return BackendSettings()
