from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from app.db.models import User
from app.db.session import get_db
from app.schemas.api import RetrainingJobResponse, RetrainingTriggerRequest
from app.services.auth_service import get_optional_user, require_roles
from app.services.retraining_service import (
    approve_retraining_job,
    execute_retraining,
    get_retraining_job,
    list_retraining_jobs,
    reject_retraining_job,
)
from app.services.watchdog_service import get_or_create_watchdog_settings

router = APIRouter(prefix="/retraining", tags=["Automatic Retraining"])


@router.post("/trigger", response_model=RetrainingJobResponse, status_code=201, summary="Trigger model retraining")
def trigger_retraining(
    payload: RetrainingTriggerRequest,
    db: Session = Depends(get_db),
    _: User | None = Depends(require_roles("ml_engineer", "operator", "admin")),
) -> RetrainingJobResponse:
    """Trigger challenger training, champion comparison, and gated promotion."""
    cfg = get_or_create_watchdog_settings(db)
    approval_mode = (
        "manual_approval"
        if payload.require_manual_approval is True
        else ("auto" if payload.require_manual_approval is False else cfg.retraining_approval_mode)
    )
    try:
        job = execute_retraining(
            db=db,
            model_id=payload.model_id,
            trigger_reason=payload.trigger_reason,
            algorithm=payload.algorithm,
            min_improvement_delta=cfg.min_improvement_delta,
            trigger_source="manual",
            use_demo_dataset=payload.use_demo_dataset,
            approval_mode=approval_mode,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    return RetrainingJobResponse.model_validate(job)


@router.post("/{job_id}/approve", response_model=RetrainingJobResponse, summary="Approve and promote challenger")
def approve_retraining(
    job_id: int,
    db: Session = Depends(get_db),
    _: User | None = Depends(require_roles("ml_engineer", "operator", "admin")),
) -> RetrainingJobResponse:
    """Approve an AWAITING_APPROVAL retraining job and deploy the challenger."""
    return RetrainingJobResponse.model_validate(approve_retraining_job(db, job_id))


@router.post("/{job_id}/reject", response_model=RetrainingJobResponse, summary="Reject challenger model")
def reject_retraining(
    job_id: int,
    db: Session = Depends(get_db),
    _: User | None = Depends(require_roles("ml_engineer", "operator", "admin")),
) -> RetrainingJobResponse:
    """Reject an AWAITING_APPROVAL retraining job and preserve the current Champion."""
    return RetrainingJobResponse.model_validate(reject_retraining_job(db, job_id))


@router.get("", response_model=list[RetrainingJobResponse], summary="List retraining history")
def get_retraining_history(
    limit: int = Query(default=50, ge=1, le=200),
    db: Session = Depends(get_db),
    _: User | None = Depends(get_optional_user),
) -> list[RetrainingJobResponse]:
    """List all retraining runs and promotion gate outcomes."""
    return [RetrainingJobResponse.model_validate(j) for j in list_retraining_jobs(db, limit=limit)]


@router.get("/{job_id}", response_model=RetrainingJobResponse, summary="Get retraining job details")
def get_retraining_detail(
    job_id: int,
    db: Session = Depends(get_db),
    _: User | None = Depends(get_optional_user),
) -> RetrainingJobResponse:
    """Fetch a single retraining job by ID."""
    job = get_retraining_job(db, job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Retraining job {job_id} not found.")
    return RetrainingJobResponse.model_validate(job)
