from fastapi import HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.models import MonitoringRecord, PredictionRecord
from app.services.deployment_service import get_active_deployment
from app.services.evaluation_service import evaluate_predictions
from app.services.registry_service import get_model_version


def evaluate_live_performance(
    db: Session,
    model_version_id: int | None = None,
    window_size: int = 200,
    drop_threshold: float | None = None,
) -> MonitoringRecord:
    """Compute rolling live performance only when actual ground-truth labels exist."""
    if model_version_id is None:
        dep = get_active_deployment(db)
        model_version_id = dep.model_version_id

    version = get_model_version(db, model_version_id)
    recent_preds = list(
        db.scalars(
            select(PredictionRecord)
            .where(PredictionRecord.model_version_id == version.id)
            .order_by(PredictionRecord.created_at.desc())
            .limit(window_size)
        )
    )
    labeled_preds = [p for p in recent_preds if p.is_labeled]

    if len(labeled_preds) < 5:
        record = MonitoringRecord(
            model_version_id=version.id,
            window_size=len(recent_preds),
            labeled_count=len(labeled_preds),
            drift_detected=False,
            drift_share=0.0,
            max_psi=0.0,
            live_metrics=None,
            performance_status="UNAVAILABLE_NO_LABELS",
            performance_degraded=False,
            baseline_metric_value=version.primary_metric_value,
            live_metric_value=None,
        )
        db.add(record)
        db.commit()
        db.refresh(record)
        return record

    y_true = [p.actual_value for p in labeled_preds]
    y_pred = [p.predicted_value for p in labeled_preds]
    live_metrics, primary_name, live_primary_value = evaluate_predictions(
        y_true=y_true,
        y_pred=y_pred,
        task_type=version.task_type,
    )

    baseline_value = version.primary_metric_value
    allowed_drop = (
        drop_threshold if drop_threshold is not None else settings.performance_drop_threshold
    )
    higher_is_better = primary_name not in ("rmse", "mae", "mse")
    if baseline_value is None:
        degraded = False
        perf_status = "AVAILABLE_NO_BASELINE"
    elif higher_is_better:
        degraded = (baseline_value - live_primary_value) >= allowed_drop
        perf_status = "AVAILABLE"
    else:
        degraded = (live_primary_value - baseline_value) >= allowed_drop
        perf_status = "AVAILABLE"

    record = MonitoringRecord(
        model_version_id=version.id,
        window_size=len(recent_preds),
        labeled_count=len(labeled_preds),
        drift_detected=False,
        drift_share=0.0,
        max_psi=0.0,
        live_metrics=live_metrics,
        performance_status=perf_status,
        performance_degraded=bool(degraded),
        baseline_metric_value=baseline_value,
        live_metric_value=live_primary_value,
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return record


def list_monitoring_records(
    db: Session,
    model_version_id: int | None = None,
    limit: int = 100,
) -> list[MonitoringRecord]:
    """List monitoring records newest first."""
    stmt = select(MonitoringRecord).order_by(MonitoringRecord.created_at.desc()).limit(limit)
    if model_version_id is not None:
        stmt = stmt.where(MonitoringRecord.model_version_id == model_version_id)
    return list(db.scalars(stmt))
