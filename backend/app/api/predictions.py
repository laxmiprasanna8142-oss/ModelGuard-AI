from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.db.models import User
from app.db.session import get_db
from app.schemas.api import (
    BatchPredictionRequest,
    GroundTruthFeedbackRequest,
    PredictionRecordResponse,
    PredictionRequest,
)
from app.services.auth_service import get_optional_user, require_roles
from app.services.explainability_service import compute_local_shap
from app.services.prediction_service import (
    attach_ground_truth,
    list_prediction_records,
    run_batch_predictions,
    run_single_prediction,
)

router = APIRouter(prefix="/predictions", tags=["Predictions"])


@router.post("/predict", response_model=PredictionRecordResponse, summary="Make a single prediction")
def predict_single(
    payload: PredictionRequest,
    db: Session = Depends(get_db),
    _: User | None = Depends(get_optional_user),
) -> PredictionRecordResponse:
    """Run inference on one feature dictionary using the active (or specified) model version."""
    record = run_single_prediction(
        db=db,
        features=payload.features,
        model_version_id=payload.model_version_id,
    )
    return PredictionRecordResponse.model_validate(record)


@router.post("/predict/batch", response_model=list[PredictionRecordResponse], summary="Make batch predictions")
def predict_batch(
    payload: BatchPredictionRequest,
    db: Session = Depends(get_db),
    _: User | None = Depends(get_optional_user),
) -> list[PredictionRecordResponse]:
    """Run batch inference and log all records."""
    records = run_batch_predictions(
        db=db,
        records=payload.records,
        model_version_id=payload.model_version_id,
    )
    return [PredictionRecordResponse.model_validate(r) for r in records]


@router.post("/{record_id}/feedback", response_model=PredictionRecordResponse, summary="Attach ground-truth label")
def submit_feedback(
    record_id: int,
    payload: GroundTruthFeedbackRequest,
    db: Session = Depends(get_db),
    _: User | None = Depends(get_optional_user),
) -> PredictionRecordResponse:
    """Attach delayed ground truth for live performance monitoring."""
    record = attach_ground_truth(db=db, record_id=record_id, actual_value=payload.actual_value)
    return PredictionRecordResponse.model_validate(record)


@router.get("/{record_id}/explain", summary="Explain a single prediction with SHAP")
def explain_prediction(
    record_id: int,
    db: Session = Depends(get_db),
    _: User | None = Depends(get_optional_user),
) -> dict:
    """Compute per-feature SHAP contributions for a logged prediction record."""
    return compute_local_shap(db, record_id=record_id)


@router.get("", response_model=list[PredictionRecordResponse], summary="List logged predictions")
def get_predictions(
    model_version_id: int | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
    db: Session = Depends(get_db),
    _: User | None = Depends(get_optional_user),
) -> list[PredictionRecordResponse]:
    """Retrieve recent prediction logs."""
    return [
        PredictionRecordResponse.model_validate(r)
        for r in list_prediction_records(db, model_version_id=model_version_id, limit=limit)
    ]
