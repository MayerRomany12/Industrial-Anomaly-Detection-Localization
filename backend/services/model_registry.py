"""Dynamic model registry and VRAM-safe LRU cache for all 4 anomaly detectors."""

from __future__ import annotations

import gc
import shutil
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Literal

import torch

from backend.config import BackendSettings
from backend.schemas import CategoryInfo, ModelInfo
from src.data.constants import MVTEC_CATEGORIES
from src.models.base import BaseAnomalyDetector

TEXTURE_CATEGORIES = frozenset({"carpet", "grid", "leather", "tile", "wood"})


class ModelNotSupportedError(ValueError):
    """Raised when a requested model name is not registered."""


class CategoryNotSupportedError(ValueError):
    """Raised when a requested MVTec category is invalid."""


class ArtifactNotFoundError(FileNotFoundError):
    """Raised when trained checkpoint artifacts for (model, category) are missing on disk."""


@dataclass(frozen=True)
class ModelSpec:
    name: str
    display_name: str
    scope: Literal["core", "extension"]
    owner: str
    tagline: str
    artifact_file: str
    loader: Callable[[Path, str], BaseAnomalyDetector]


def _load_autoencoder(artifact_dir: Path, device: str) -> BaseAnomalyDetector:
    from src.models.autoencoder.detector import AutoencoderDetector

    return AutoencoderDetector.load(artifact_dir=artifact_dir, device=device)


def _load_padim(artifact_dir: Path, device: str) -> BaseAnomalyDetector:
    from src.models.padim.detector import PaDiMDetector

    return PaDiMDetector.load(artifact_dir=artifact_dir, device=device)


def _load_patchcore(artifact_dir: Path, device: str) -> BaseAnomalyDetector:
    from src.models.patchcore.detector import PatchCoreDetector

    return PatchCoreDetector.load(artifact_dir=artifact_dir, device=device)


def _load_efficientad(artifact_dir: Path, device: str) -> BaseAnomalyDetector:
    from src.models.efficientad.detector import EfficientADDetector

    return EfficientADDetector.load(artifact_dir=artifact_dir, device=device)


MODEL_SPECS: dict[str, ModelSpec] = {
    "patchcore": ModelSpec(
        name="patchcore",
        display_name="PatchCore",
        scope="core",
        owner="Menna",
        tagline="Highest overall accuracy (98.8% Image AUROC) via memory-bank coreset matching.",
        artifact_file="memory_bank.pt",
        loader=_load_patchcore,
    ),
    "efficientad": ModelSpec(
        name="efficientad",
        display_name="EfficientAD-M",
        scope="extension",
        owner="Mayer",
        tagline="Best accuracy-speed balance & top Pixel F1 (44.9%) via Student-Teacher + AE.",
        artifact_file="checkpoint.pt",
        loader=_load_efficientad,
    ),
    "padim": ModelSpec(
        name="padim",
        display_name="PaDiM",
        scope="core",
        owner="Sedeq",
        tagline="Fastest inference (6.9 ms internal) with strong Pixel AUROC (96.6%).",
        artifact_file="stats.pt",
        loader=_load_padim,
    ),
    "autoencoder": ModelSpec(
        name="autoencoder",
        display_name="Autoencoder",
        scope="core",
        owner="Galal",
        tagline="Ultra-lightweight reconstruction baseline (45 MB peak VRAM, 24 MB/category).",
        artifact_file="checkpoint.pt",
        loader=_load_autoencoder,
    ),
}

MODEL_ORDER: tuple[str, ...] = ("patchcore", "efficientad", "padim", "autoencoder")


def format_category_label(category: str) -> str:
    return category.replace("_", " ").title()


class ModelRegistry:
    """Scans `ARTIFACTS_ROOT` dynamically and serves detectors with a VRAM-safe LRU cache."""

    def __init__(self, settings: BackendSettings) -> None:
        self.settings = settings
        self._lock = threading.RLock()
        self._cache: OrderedDict[tuple[str, str, str], BaseAnomalyDetector] = OrderedDict()
        self._remote_files: set[str] = set()
        self._remote_checked_at: float = 0.0

    def _get_hf_remote_files(self) -> set[str]:
        repo_id = self.settings.hf_assets_repo
        if not repo_id:
            return set()
        now = time.monotonic()
        if self._remote_checked_at > 0 and (now - self._remote_checked_at) < 60.0:
            return self._remote_files
        try:
            from huggingface_hub import HfApi

            api = HfApi(token=self.settings.hf_token)
            files = set(api.list_repo_files(repo_id=repo_id, repo_type="dataset"))
            self._remote_files = files
            self._remote_checked_at = now
        except Exception:
            self._remote_checked_at = now
        return self._remote_files

    @property
    def loaded_count(self) -> int:
        with self._lock:
            return len(self._cache)

    def validate_model_name(self, model_name: str) -> ModelSpec:
        key = model_name.strip().lower()
        if key not in MODEL_SPECS:
            supported = ", ".join(MODEL_ORDER)
            raise ModelNotSupportedError(
                f"Unsupported model '{model_name}'. Supported models: {supported}."
            )
        return MODEL_SPECS[key]

    def validate_category(self, category: str) -> str:
        key = category.strip().lower()
        if key not in MVTEC_CATEGORIES:
            raise CategoryNotSupportedError(
                f"Unsupported MVTec category '{category}'. Expected one of: {', '.join(MVTEC_CATEGORIES)}."
            )
        return key

    def artifact_dir_for(self, model_name: str, category: str) -> Path:
        return self.settings.artifacts_root / model_name / category

    def _is_local_artifact_present(self, spec: ModelSpec, cat: str) -> bool:
        art_dir = self.artifact_dir_for(spec.name, cat)
        return (art_dir / "config.json").is_file() and (art_dir / spec.artifact_file).is_file()

    def is_artifact_available(self, model_name: str, category: str) -> bool:
        spec = self.validate_model_name(model_name)
        cat = self.validate_category(category)
        if self._is_local_artifact_present(spec, cat):
            return True
        if self.settings.hf_assets_repo:
            remote = self._get_hf_remote_files()
            cfg_rel = f"artifacts/{spec.name}/{cat}/config.json"
            wt_rel = f"artifacts/{spec.name}/{cat}/{spec.artifact_file}"
            return cfg_rel in remote and wt_rel in remote
        return False

    def _ensure_local_artifact(self, spec: ModelSpec, cat: str) -> Path:
        art_dir = self.artifact_dir_for(spec.name, cat)
        if self._is_local_artifact_present(spec, cat):
            return art_dir
        if self.settings.hf_assets_repo:
            try:
                from huggingface_hub import hf_hub_download

                art_dir.mkdir(parents=True, exist_ok=True)
                for fname in ("config.json", spec.artifact_file):
                    cached_path = hf_hub_download(
                        repo_id=self.settings.hf_assets_repo,
                        repo_type="dataset",
                        filename=f"artifacts/{spec.name}/{cat}/{fname}",
                        token=self.settings.hf_token,
                    )
                    target = art_dir / fname
                    if not target.is_file():
                        shutil.copy2(cached_path, target)
            except Exception as exc:
                raise ArtifactNotFoundError(
                    f"Failed to download '{spec.name}/{cat}' from HF repo "
                    f"'{self.settings.hf_assets_repo}': {exc}"
                ) from exc
        return art_dir

    def list_models(self) -> list[ModelInfo]:
        infos: list[ModelInfo] = []
        for name in MODEL_ORDER:
            spec = MODEL_SPECS[name]
            available_cats: list[str] = []
            missing_cats: list[str] = []
            for cat in MVTEC_CATEGORIES:
                if self.is_artifact_available(name, cat):
                    available_cats.append(cat)
                else:
                    missing_cats.append(cat)
            infos.append(
                ModelInfo(
                    name=spec.name,
                    display_name=spec.display_name,
                    scope=spec.scope,
                    owner=spec.owner,
                    tagline=spec.tagline,
                    artifact_file=spec.artifact_file,
                    available=len(available_cats) > 0,
                    available_categories=available_cats,
                    missing_categories=missing_cats,
                    available_count=len(available_cats),
                    total_categories=len(MVTEC_CATEGORIES),
                )
            )
        return infos

    def get_default_model(self) -> str:
        models = self.list_models()
        for m in models:
            if m.available:
                return m.name
        return "efficientad"

    def list_categories(self) -> list[CategoryInfo]:
        categories: list[CategoryInfo] = []
        for cat in MVTEC_CATEGORIES:
            avail_models = [
                name for name in MODEL_ORDER if self.is_artifact_available(name, cat)
            ]
            test_dir = self.settings.mvtec_root / cat / "test"
            has_samples = test_dir.is_dir() and any(test_dir.iterdir())
            categories.append(
                CategoryInfo(
                    name=cat,
                    display_name=format_category_label(cat),
                    group="texture" if cat in TEXTURE_CATEGORIES else "object",
                    available_models=avail_models,
                    has_demo_samples=has_samples,
                )
            )
        return categories

    def get_detector(self, model_name: str, category: str) -> BaseAnomalyDetector:
        """Load or retrieve a cached detector for `(model_name, category)`."""
        spec = self.validate_model_name(model_name)
        cat = self.validate_category(category)
        art_dir = self._ensure_local_artifact(spec, cat)

        if not self._is_local_artifact_present(spec, cat):
            raise ArtifactNotFoundError(
                f"Model artifacts for '{spec.display_name}' ({spec.name}) on category '{cat}' "
                f"were not found in '{art_dir}'. Place 'config.json' and '{spec.artifact_file}' "
                f"inside '{art_dir}' (see docs/app_setup.md)."
            )

        cache_key = (spec.name, cat, str(art_dir.resolve()))
        with self._lock:
            if cache_key in self._cache:
                self._cache.move_to_end(cache_key)
                return self._cache[cache_key]

            # Evict oldest detector before loading new one to protect 4 GB VRAM GPUs.
            while len(self._cache) >= self.settings.model_cache_size:
                _, evicted = self._cache.popitem(last=False)
                del evicted
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            detector = spec.loader(art_dir, self.settings.device)
            self._cache[cache_key] = detector
            return detector

    def clear_cache(self) -> None:
        with self._lock:
            self._cache.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
