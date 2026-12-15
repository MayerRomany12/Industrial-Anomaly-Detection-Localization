"""Task 5 benchmark evaluation summary and visual assets endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Request

from backend.schemas import EvaluationAssetsResponse, EvaluationSummaryResponse
from backend.services.evaluation_service import EvaluationService

router = APIRouter(prefix="/api/evaluation", tags=["evaluation"])


def _get_eval_service(request: Request) -> EvaluationService:
    return request.app.state.evaluation_service


@router.get("/summary", response_model=EvaluationSummaryResponse)
def evaluation_summary(request: Request) -> EvaluationSummaryResponse:
    return _get_eval_service(request).get_summary()


@router.get("/assets", response_model=EvaluationAssetsResponse)
def evaluation_assets(request: Request) -> EvaluationAssetsResponse:
    return _get_eval_service(request).get_assets()
