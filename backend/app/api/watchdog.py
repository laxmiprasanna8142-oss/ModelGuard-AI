from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.db.models import User
from app.db.session import get_db
from app.schemas.api import WatchdogConfigUpdate, WatchdogExecutionResponse
from app.services.auth_service import get_optional_user, require_roles
from app.services.watchdog_service import (
    HEALTH_STATUS_RULES,
    get_background_jobs_summary,
    get_or_create_watchdog_settings,
    is_scheduler_running,
    list_watchdog_history,
    reschedule_watchdog,
    run_watchdog_cycle,
)

router = APIRouter(prefix="/watchdog", tags=["Cloud Watchdog"])


@router.get("/status", summary="Get Cloud Watchdog configuration and scheduler status")
def watchdog_status(
    db: Session = Depends(get_db),
    _: User | None = Depends(get_optional_user),
) -> dict:
    """Return Watchdog thresholds, APScheduler state, health status rules, and timestamps."""
    cfg = get_or_create_watchdog_settings(db)
    return {
        "enabled": cfg.enabled,
        "scheduler_running": is_scheduler_running(),
        "interval_seconds": cfg.interval_seconds,
        "min_incoming_records": cfg.min_incoming_records,
        "allow_auto_retrain": cfg.allow_auto_retrain,
        "retraining_approval_mode": cfg.retraining_approval_mode,
        "min_drifted_features_for_retrain": cfg.min_drifted_features_for_retrain,
        "auto_rollback_on_failure": cfg.auto_rollback_on_failure,
        "psi_warning_threshold": cfg.psi_warning_threshold,
        "psi_critical_threshold": cfg.psi_critical_threshold,
        "drift_share_threshold": cfg.drift_share_threshold,
        "performance_drop_threshold": cfg.performance_drop_threshold,
        "missing_rate_warning_threshold": cfg.missing_rate_warning_threshold,
        "cooldown_minutes": cfg.cooldown_minutes,
        "min_improvement_delta": cfg.min_improvement_delta,
        "min_labeled_samples_for_retraining": cfg.min_labeled_samples_for_retraining,
        "repeated_drift_windows_required": cfg.repeated_drift_windows_required,
        "low_confidence_threshold": cfg.low_confidence_threshold,
        "ood_rate_warning_threshold": cfg.ood_rate_warning_threshold,
        "last_checked_at": cfg.last_checked_at,
        "last_retrained_at": cfg.last_retrained_at,
        "health_status_rules": HEALTH_STATUS_RULES,
    }


@router.put("/config", summary="Update Cloud Watchdog configuration")
def update_watchdog_config(
    payload: WatchdogConfigUpdate,
    db: Session = Depends(get_db),
    _: User | None = Depends(require_roles("ml_engineer", "operator", "admin")),
) -> dict:
    """Persist updated Watchdog thresholds and reschedule APScheduler."""
    cfg = get_or_create_watchdog_settings(db)
    cfg.enabled = payload.enabled
    cfg.interval_seconds = payload.interval_seconds
    cfg.min_incoming_records = payload.min_incoming_records
    cfg.allow_auto_retrain = payload.allow_auto_retrain
    cfg.retraining_approval_mode = payload.retraining_approval_mode
    cfg.min_drifted_features_for_retrain = payload.min_drifted_features_for_retrain
    cfg.auto_rollback_on_failure = payload.auto_rollback_on_failure
    cfg.psi_warning_threshold = payload.psi_warning_threshold
    cfg.psi_critical_threshold = payload.psi_critical_threshold
    cfg.drift_share_threshold = payload.drift_share_threshold
    cfg.performance_drop_threshold = payload.performance_drop_threshold
    cfg.missing_rate_warning_threshold = payload.missing_rate_warning_threshold
    cfg.cooldown_minutes = payload.cooldown_minutes
    cfg.min_improvement_delta = payload.min_improvement_delta
    cfg.min_labeled_samples_for_retraining = payload.min_labeled_samples_for_retraining
    cfg.repeated_drift_windows_required = payload.repeated_drift_windows_required
    cfg.low_confidence_threshold = payload.low_confidence_threshold
    cfg.ood_rate_warning_threshold = payload.ood_rate_warning_threshold
    db.commit()
    db.refresh(cfg)

    reschedule_watchdog(cfg.interval_seconds, cfg.enabled)
    return watchdog_status(db=db)


@router.post("/run-now", response_model=WatchdogExecutionResponse, summary="Trigger Watchdog inspection immediately")
def trigger_watchdog_now(
    db: Session = Depends(get_db),
    _: User | None = Depends(require_roles("ml_engineer", "operator", "admin")),
) -> WatchdogExecutionResponse:
    """Run one immediate Cloud Watchdog inspection cycle across active deployments."""
    histories = run_watchdog_cycle(db, force=True)
    return WatchdogExecutionResponse.model_validate(histories[0])


@router.get("/jobs", summary="Inspect scheduled and background MLOps jobs")
def background_jobs(
    db: Session = Depends(get_db),
    _: User | None = Depends(get_optional_user),
) -> dict:
    """List APScheduler scheduled tasks alongside recent training & retraining jobs."""
    return get_background_jobs_summary(db)


@router.get("/history", response_model=list[WatchdogExecutionResponse], summary="List Watchdog execution history")
def watchdog_history(
    limit: int = Query(default=50, ge=1, le=200),
    db: Session = Depends(get_db),
    _: User | None = Depends(get_optional_user),
) -> list[WatchdogExecutionResponse]:
    """List past Watchdog inspection ticks with health status, issues, and corrective actions."""
    return [WatchdogExecutionResponse.model_validate(h) for h in list_watchdog_history(db, limit=limit)]
