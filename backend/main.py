"""FastAPI application factory and entrypoint for Industrial Anomaly Detection & Localization."""

from __future__ import annotations

import shutil
import threading
from pathlib import Path

import torch
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.config import BackendSettings, load_settings
from backend.routers import evaluation as evaluation_router
from backend.routers import inference as inference_router
from backend.schemas import HealthResponse
from backend.services.evaluation_service import EvaluationService
from backend.services.inference_service import InferenceService
from backend.services.model_registry import ModelRegistry


def create_app(settings: BackendSettings | None = None) -> FastAPI:
    """Create and configure the FastAPI application."""
    cfg = settings if settings is not None else load_settings()

    app = FastAPI(
        title="Industrial Anomaly Detection & Localization API",
        description=(
            "Unified FastAPI inference, defect localization, batch QA, and Task 5 benchmark "
            "backend for MVTec AD across Autoencoder, PaDiM, PatchCore, and EfficientAD-M."
        ),
        version="1.0.0",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_origin_regex=r"https?://.*\.(vercel\.app|streamlit\.app|hf\.space|ngrok-free\.app|trycloudflare\.com|lhr\.life)",
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    registry = ModelRegistry(cfg)
    inference_service = InferenceService(cfg, registry)
    evaluation_service = EvaluationService(cfg)

    app.state.settings = cfg
    app.state.registry = registry
    app.state.inference_service = inference_service
    app.state.evaluation_service = evaluation_service

    app.include_router(inference_router.router)
    app.include_router(evaluation_router.router)

    if cfg.eval_results_dir.is_dir():
        app.mount(
            "/static/evaluation",
            StaticFiles(directory=str(cfg.eval_results_dir)),
            name="evaluation_static",
        )

    if cfg.hf_assets_repo and not cfg.mvtec_root.is_dir():
        def _sync_demo_mvtec() -> None:
            try:
                from huggingface_hub import snapshot_download

                dl_root = Path(
                    snapshot_download(
                        repo_id=cfg.hf_assets_repo,  # type: ignore[arg-type]
                        repo_type="dataset",
                        allow_patterns=["demo_mvtec/**"],
                        token=cfg.hf_token,
                    )
                )
                src_demo = dl_root / "demo_mvtec"
                if src_demo.is_dir() and not cfg.mvtec_root.is_dir():
                    cfg.mvtec_root.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copytree(src_demo, cfg.mvtec_root, dirs_exist_ok=True)
            except Exception:
                pass

        threading.Thread(target=_sync_demo_mvtec, daemon=True).start()

    @app.get("/api/health", response_model=HealthResponse, tags=["system"])
    def health(request: Request) -> HealthResponse:
        reg: ModelRegistry = request.app.state.registry
        eval_svc: EvaluationService = request.app.state.evaluation_service
        cuda_ok = bool(torch.cuda.is_available())
        gpu_name = torch.cuda.get_device_name(0) if cuda_ok else None
        avail_models = sum(1 for m in reg.list_models() if m.available)
        return HealthResponse(
            status="ok",
            device=cfg.device,
            cuda_available=cuda_ok,
            gpu_name=gpu_name,
            artifacts_root=str(cfg.artifacts_root),
            mvtec_available=cfg.mvtec_root.is_dir(),
            evaluation_available=eval_svc.is_available(),
            loaded_models_count=reg.loaded_count,
            available_models_count=avail_models,
        )

    # Serve built Qualora React SPA directly at "/" when dist/ exists so opening the
    # Cloudflare/ngrok tunnel URL directly in a browser ALSO launches the full web app!
    react_dist = cfg.repo_root / "frontend" / "react_app" / "dist"
    if (react_dist / "index.html").is_file():
        if (react_dist / "assets").is_dir():
            app.mount(
                "/assets",
                StaticFiles(directory=str(react_dist / "assets")),
                name="react_assets",
            )

        @app.get("/", include_in_schema=False)
        def serve_react_index() -> FileResponse:
            return FileResponse(react_dist / "index.html")

    return app


app = create_app()
