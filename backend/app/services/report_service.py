from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.lifecycle import ACTIVE_SERVING_STATUSES, ModelLifecycleStatus
from app.db.models import (
    Alert,
    Dataset,
    Deployment,
    DriftReport,
    MLModel,
    ModelVersion,
    MonitoringRecord,
    PredictionRecord,
    RetrainingJob,
    UnexpectedDataEvent,
)
from app.services.health_score_service import compute_version_health_score


def get_dashboard_overview(db: Session) -> dict[str, Any]:
    """Aggregate real-time platform KPIs, model health summary, and trends from PostgreSQL."""
    total_models = int(db.scalar(select(func.count(ModelVersion.id))) or 0)
    imported_models = int(
        db.scalar(
            select(func.count(ModelVersion.id)).where(ModelVersion.origin == "IMPORTED")
        )
        or 0
    )
    trained_models = total_models - imported_models
    deployed_models = int(
        db.scalar(select(func.count(Deployment.id)).where(Deployment.is_active.is_(True))) or 0
    )
    drift_events = int(
        db.scalar(
            select(func.count(DriftReport.id)).where(
                DriftReport.dataset_drift_detected.is_(True)
            )
        )
        or 0
    )
    unexpected_events = int(
        db.scalar(
            select(func.count(UnexpectedDataEvent.id)).where(
                UnexpectedDataEvent.event_status != "Normal"
            )
        )
        or 0
    )
    retraining_count = int(db.scalar(select(func.count(RetrainingJob.id))) or 0)
    dataset_count = int(db.scalar(select(func.count(Dataset.id))) or 0)
    prediction_count = int(db.scalar(select(func.count(PredictionRecord.id))) or 0)
    open_alerts = int(
        db.scalar(select(func.count(Alert.id)).where(Alert.resolution_status == "OPEN")) or 0
    )

    versions = list(db.scalars(select(ModelVersion).order_by(ModelVersion.created_at.desc()).limit(20)))
    model_names = {
        m.id: m.name for m in db.scalars(select(MLModel))
    }

    attention_count = 0
    health_overview: list[dict[str, Any]] = []
    for ver in versions:
        latest_mon = db.scalar(
            select(MonitoringRecord)
            .where(MonitoringRecord.model_version_id == ver.id)
            .order_by(MonitoringRecord.created_at.desc())
            .limit(1)
        )
        health_score = compute_version_health_score(db, ver)
        needs_attention = bool(
            latest_mon and (latest_mon.drift_detected or latest_mon.performance_degraded)
        )
        if ver.status in ACTIVE_SERVING_STATUSES and needs_attention:
            attention_count += 1

        health_label = (
            "Attention Needed"
            if needs_attention
            else (
                "Superseded"
                if ver.status == ModelLifecycleStatus.ARCHIVED.value
                else "Healthy"
            )
        )
        health_overview.append(
            {
                "id": ver.id,
                "model_id": ver.model_id,
                "model_name": model_names.get(ver.model_id, f"Model #{ver.model_id}"),
                "origin": ver.origin,
                "version_tag": ver.version_tag,
                "task_type": ver.task_type,
                "status": ver.status,
                "health": health_label,
                "health_score": health_score["overall_score"],
                "performance_assessed": health_score["performance_assessed"],
                "health_factors": health_score["factors"],
                "max_psi": round(latest_mon.max_psi, 4) if latest_mon else 0.0,
                "primary_metric_name": ver.primary_metric_name,
                "primary_metric_value": ver.primary_metric_value,
                "live_metric_value": latest_mon.live_metric_value if latest_mon else None,
            }
        )

    recent_mon = list(
        db.scalars(
            select(MonitoringRecord).order_by(MonitoringRecord.created_at.asc()).limit(30)
        )
    )
    trend_points = [
        {
            "timestamp": rec.created_at.isoformat(),
            "model_version_id": rec.model_version_id,
            "max_psi": rec.max_psi,
            "drift_share": rec.drift_share,
            "live_metric_value": rec.live_metric_value,
            "baseline_metric_value": rec.baseline_metric_value,
        }
        for rec in recent_mon
    ]

    return {
        "kpis": {
            "total_models": total_models,
            "trained_models": trained_models,
            "imported_models": imported_models,
            "deployed_models": deployed_models,
            "attention_required": attention_count,
            "drift_events": drift_events,
            "unexpected_events": unexpected_events,
            "retraining_activities": retraining_count,
            "datasets": dataset_count,
            "predictions": prediction_count,
            "unacknowledged_alerts": open_alerts,
        },
        "health_overview": health_overview,
        "performance_trends": trend_points,
    }
