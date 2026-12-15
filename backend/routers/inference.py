"""Inference, multi-model comparison, batch QA, and demo sample endpoints."""

from __future__ import annotations

from fastapi import APIRouter, File, Form, HTTPException, Query, Request, UploadFile
from pydantic import BaseModel, Field

from backend.schemas import (
    BatchPresetId,
    BatchPresetsResponse,
    BatchResponse,
    CategoriesResponse,
    ColormapName,
    CompareResponse,
    ModelsResponse,
    PredictionResponse,
    SamplesResponse,
)
from backend.services.inference_service import (
    InferenceService,
    InvalidImageError,
    SampleNotFoundError,
)
from backend.services.model_registry import (
    ArtifactNotFoundError,
    CategoryNotSupportedError,
    ModelNotSupportedError,
    ModelRegistry,
)

router = APIRouter(prefix="/api", tags=["inference"])


class SamplePredictRequest(BaseModel):
    sample_id: str
    model: str
    colormap: ColormapName = "turbo"
    overlay_alpha: float = Field(default=0.48, ge=0.0, le=1.0)
    draw_boxes: bool = True
    include_ground_truth: bool = True


class SampleCompareRequest(BaseModel):
    sample_id: str
    models: list[str] | None = None
    colormap: ColormapName = "turbo"
    overlay_alpha: float = Field(default=0.48, ge=0.0, le=1.0)
    draw_boxes: bool = True
    include_ground_truth: bool = True


class SampleBatchRequest(BaseModel):
    category: str
    model: str
    preset_id: BatchPresetId = "balanced_shift"
    colormap: ColormapName = "turbo"
    overlay_alpha: float = Field(default=0.48, ge=0.0, le=1.0)
    draw_boxes: bool = True
    include_ground_truth: bool = True


def _get_registry(request: Request) -> ModelRegistry:
    return request.app.state.registry


def _get_inference(request: Request) -> InferenceService:
    return request.app.state.inference_service


def _translate_error(exc: Exception) -> HTTPException:
    if isinstance(exc, InvalidImageError):
        return HTTPException(status_code=400, detail=str(exc))
    if isinstance(exc, (ModelNotSupportedError, CategoryNotSupportedError, ValueError)):
        return HTTPException(status_code=422, detail=str(exc))
    if isinstance(exc, SampleNotFoundError):
        return HTTPException(status_code=404, detail=str(exc))
    if isinstance(exc, ArtifactNotFoundError):
        return HTTPException(status_code=503, detail=str(exc))
    return HTTPException(status_code=500, detail=f"Unexpected inference error: {exc}")


@router.get("/models", response_model=ModelsResponse)
def list_models(request: Request) -> ModelsResponse:
    registry = _get_registry(request)
    models = registry.list_models()
    return ModelsResponse(models=models, default_model=registry.get_default_model())


@router.get("/categories", response_model=CategoriesResponse)
def list_categories(request: Request) -> CategoriesResponse:
    registry = _get_registry(request)
    return CategoriesResponse(categories=registry.list_categories())


@router.post("/predict", response_model=PredictionResponse)
async def predict_single(
    request: Request,
    file: UploadFile = File(...),
    model: str = Form(...),
    category: str = Form(...),
    colormap: str = Form("turbo"),
    overlay_alpha: float = Form(0.48),
    draw_boxes: bool = Form(True),
) -> PredictionResponse:
    if not (0.0 <= overlay_alpha <= 1.0):
        raise HTTPException(status_code=422, detail="overlay_alpha must be between 0.0 and 1.0.")

    raw_bytes = await file.read()
    filename = file.filename or "uploaded_image.png"
    service = _get_inference(request)
    try:
        return service.predict_single(
            raw_bytes=raw_bytes,
            filename=filename,
            model_name=model,
            category=category,
            colormap=colormap,
            overlay_alpha=overlay_alpha,
            draw_boxes=draw_boxes,
        )
    except Exception as exc:
        raise _translate_error(exc) from exc


@router.post("/predict/compare", response_model=CompareResponse)
async def compare_models(
    request: Request,
    file: UploadFile = File(...),
    category: str = Form(...),
    models: str | None = Form(None),
    colormap: str = Form("turbo"),
    overlay_alpha: float = Form(0.48),
    draw_boxes: bool = Form(True),
) -> CompareResponse:
    if not (0.0 <= overlay_alpha <= 1.0):
        raise HTTPException(status_code=422, detail="overlay_alpha must be between 0.0 and 1.0.")

    raw_bytes = await file.read()
    filename = file.filename or "uploaded_image.png"
    model_list = [m.strip() for m in models.split(",") if m.strip()] if models else None
    service = _get_inference(request)
    try:
        return service.compare_models(
            raw_bytes=raw_bytes,
            filename=filename,
            category=category,
            model_names=model_list,
            colormap=colormap,
            overlay_alpha=overlay_alpha,
            draw_boxes=draw_boxes,
        )
    except Exception as exc:
        raise _translate_error(exc) from exc


@router.post("/predict/batch", response_model=BatchResponse)
async def predict_batch(
    request: Request,
    files: list[UploadFile] = File(...),
    model: str = Form(...),
    category: str = Form(...),
    colormap: str = Form("turbo"),
    overlay_alpha: float = Form(0.48),
    draw_boxes: bool = Form(True),
) -> BatchResponse:
    if not (0.0 <= overlay_alpha <= 1.0):
        raise HTTPException(status_code=422, detail="overlay_alpha must be between 0.0 and 1.0.")

    payloads: list[tuple[str, bytes]] = []
    for f in files:
        payloads.append((f.filename or "image.png", await f.read()))

    service = _get_inference(request)
    try:
        return service.predict_batch(
            files=payloads,
            model_name=model,
            category=category,
            colormap=colormap,
            overlay_alpha=overlay_alpha,
            draw_boxes=draw_boxes,
        )
    except Exception as exc:
        raise _translate_error(exc) from exc


@router.get("/samples", response_model=SamplesResponse)
def list_samples(
    request: Request,
    category: str = Query(..., description="MVTec AD category name"),
    max_per_defect: int = Query(2, ge=1, le=5),
) -> SamplesResponse:
    service = _get_inference(request)
    try:
        return service.list_samples(category=category, max_per_defect=max_per_defect)
    except Exception as exc:
        raise _translate_error(exc) from exc


@router.post("/samples/predict", response_model=PredictionResponse)
def predict_sample(request: Request, body: SamplePredictRequest) -> PredictionResponse:
    service = _get_inference(request)
    try:
        return service.predict_sample(
            sample_id=body.sample_id,
            model_name=body.model,
            colormap=body.colormap,
            overlay_alpha=body.overlay_alpha,
            draw_boxes=body.draw_boxes,
            include_ground_truth=body.include_ground_truth,
        )
    except Exception as exc:
        raise _translate_error(exc) from exc


@router.post("/samples/compare", response_model=CompareResponse)
def compare_sample(request: Request, body: SampleCompareRequest) -> CompareResponse:
    service = _get_inference(request)
    try:
        return service.compare_sample(
            sample_id=body.sample_id,
            model_names=body.models,
            colormap=body.colormap,
            overlay_alpha=body.overlay_alpha,
            draw_boxes=body.draw_boxes,
            include_ground_truth=body.include_ground_truth,
        )
    except Exception as exc:
        raise _translate_error(exc) from exc


@router.get("/samples/presets", response_model=BatchPresetsResponse)
def list_batch_presets(
    request: Request,
    category: str = Query(..., description="MVTec AD category name"),
) -> BatchPresetsResponse:
    service = _get_inference(request)
    try:
        return service.list_batch_presets(category=category)
    except Exception as exc:
        raise _translate_error(exc) from exc


@router.post("/samples/batch", response_model=BatchResponse)
def predict_preset_batch(request: Request, body: SampleBatchRequest) -> BatchResponse:
    service = _get_inference(request)
    try:
        return service.predict_preset_batch(
            category=body.category,
            model_name=body.model,
            preset_id=body.preset_id,
            colormap=body.colormap,
            overlay_alpha=body.overlay_alpha,
            draw_boxes=body.draw_boxes,
            include_ground_truth=body.include_ground_truth,
        )
    except Exception as exc:
        raise _translate_error(exc) from exc
