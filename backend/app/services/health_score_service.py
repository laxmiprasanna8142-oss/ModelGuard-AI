from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.lifecycle import ACTIVE_SERVING_STATUSES
from app.db.models import (
    Deployment,
    DriftReport,
    MLModel,
    ModelVersion,
    MonitoringRecord,
    PredictionRecord,
)
from app.services.deployment_service import get_loaded_bundle


def compute_version_health_score(db: Session, version: ModelVersion) -> dict[str, Any]:
    """Compute a transparent, factor-by-factor health score without inventing unassessed metrics."""
    ml_model = db.get(MLModel, version.model_id)
    latest_drift = db.scalar(
        select(DriftReport)
        .where(DriftReport.model_version_id == version.id)
        .order_by(DriftReport.created_at.desc())
        .limit(1)
    )
    latest_perf = db.scalar(
        select(MonitoringRecord)
        .where(
            MonitoringRecord.model_version_id == version.id,
            MonitoringRecord.performance_status.in_(["AVAILABLE", "AVAILABLE_NO_BASELINE"]),
        )
        .order_by(MonitoringRecord.created_at.desc())
        .limit(1)
    )
    active_dep = db.scalar(
        select(Deployment).where(
            Deployment.model_version_id == version.id,
            Deployment.is_active.is_(True),
        )
    )
    total_preds = int(
        db.scalar(
            select(func.count(PredictionRecord.id)).where(
                PredictionRecord.model_version_id == version.id
            )
        )
        or 0
    )
    error_preds = int(
        db.scalar(
            select(func.count(PredictionRecord.id)).where(
                PredictionRecord.model_version_id == version.id,
                PredictionRecord.status == "ERROR",
            )
        )
        or 0
    )

    factors: list[dict[str, Any]] = []

    # 1. Data Drift Factor (weight 0.30)
    if latest_drift is not None:
        max_psi = float(latest_drift.max_psi)
        drift_score = round(max(0.0, min(100.0, (1.0 - max_psi / 0.50) * 100.0)), 1)
        factors.append(
            {
                "name": "Data Drift",
                "weight": 0.30,
                "available": True,
                "score": drift_score,
                "status": "Critical" if latest_drift.dataset_drift_detected else ("Warning" if max_psi >= 0.10 else "Healthy"),
                "detail": f"Max PSI = {max_psi:.3f}, Drift Share = {latest_drift.drift_share:.2f}",
            }
        )
    else:
        factors.append(
            {
                "name": "Data Drift",
                "weight": 0.30,
                "available": False,
                "score": None,
                "status": "Unassessed",
                "detail": "No drift check executed yet.",
            }
        )

    # 2. Performance Factor (weight 0.35) — strictly unavailable when labels absent
    if latest_perf is not None and latest_perf.live_metric_value is not None:
        raw_base = (
            latest_perf.baseline_metric_value
            if latest_perf.baseline_metric_value is not None
            else version.primary_metric_value
        )
        live_val = float(latest_perf.live_metric_value)
        if raw_base is not None:
            base_val = float(raw_base)
            higher_is_better = version.primary_metric_name not in ("rmse", "mae", "mse")
            drop = max(0.0, base_val - live_val) if higher_is_better else max(0.0, live_val - base_val)
            perf_score = round(max(0.0, min(100.0, (1.0 - drop / 0.25) * 100.0)), 1)
            detail = f"Live {version.primary_metric_name} = {live_val:.3f} vs Baseline {base_val:.3f} ({latest_perf.labeled_count} labels)"
        else:
            higher_is_better = version.primary_metric_name not in ("rmse", "mae", "mse")
            perf_score = round(max(0.0, min(100.0, live_val * 100.0)), 1) if higher_is_better and live_val <= 1.0 else 80.0
            detail = f"Live metric = {live_val:.3f} ({latest_perf.labeled_count} labels; imported baseline N/A)"
        factors.append(
            {
                "name": "Performance Metrics",
                "weight": 0.35,
                "available": True,
                "score": perf_score,
                "status": "Degraded" if latest_perf.performance_degraded else "Healthy",
                "detail": detail,
            }
        )
        performance_assessed = True
    else:
        factors.append(
            {
                "name": "Performance Metrics",
                "weight": 0.35,
                "available": False,
                "score": None,
                "status": "Unavailable (Pending Labels)",
                "detail": "Performance cannot yet be assessed because labeled outcomes are unavailable.",
            }
        )
        performance_assessed = False

    # 3. Data Quality Factor (weight 0.15)
    if latest_drift is not None and latest_drift.missing_value_changes:
        delta_pct = abs(float(latest_drift.missing_value_changes.get("overall_delta_pct", 0.0)))
        quality_score = round(max(0.0, min(100.0, 100.0 - delta_pct * 4.0)), 1)
        factors.append(
            {
                "name": "Data Quality",
                "weight": 0.15,
                "available": True,
                "score": quality_score,
                "status": "Warning" if delta_pct >= 5.0 else "Healthy",
                "detail": f"Missing-value rate delta = {delta_pct:.2f}%",
            }
        )
    else:
        factors.append(
            {
                "name": "Data Quality",
                "weight": 0.15,
                "available": False,
                "score": None,
                "status": "Unassessed",
                "detail": "Awaiting incoming data quality check.",
            }
        )

    # 4. Prediction Service Availability Factor (weight 0.20)
    artifact_ok = False
    artifact_detail = "Not deployed"
    if active_dep is not None or version.status in ACTIVE_SERVING_STATUSES:
        try:
            get_loaded_bundle(version)
            artifact_ok = True
            error_rate = (error_preds / total_preds) if total_preds > 0 else 0.0
            avail_score = round(max(0.0, (1.0 - error_rate * 5.0) * 100.0), 1)
            artifact_detail = f"Joblib loaded; {total_preds} requests, {error_preds} error(s)"
        except Exception as exc:
            avail_score = 0.0
            artifact_detail = f"Artifact load failure: {exc}"
        factors.append(
            {
                "name": "Prediction Service Availability",
                "weight": 0.20,
                "available": True,
                "score": avail_score,
                "status": "Healthy" if artifact_ok and error_preds == 0 else "Unavailable",
                "detail": artifact_detail,
            }
        )
    else:
        factors.append(
            {
                "name": "Prediction Service Availability",
                "weight": 0.20,
                "available": False,
                "score": None,
                "status": "Not Deployed",
                "detail": "Model version is not currently deployed.",
            }
        )

    # Compute normalized weighted average strictly over assessed (available) factors
    assessed = [f for f in factors if f["available"] and f["score"] is not None]
    total_weight = sum(f["weight"] for f in assessed)
    overall_score = (
        round(sum(f["score"] * f["weight"] for f in assessed) / total_weight, 1)
        if total_weight > 0
        else None
    )

    return {
        "model_id": version.model_id,
        "model_name": ml_model.name if ml_model else f"Model #{version.model_id}",
        "model_version_id": version.id,
        "version_tag": version.version_tag,
        "lifecycle_status": version.status,
        "overall_score": overall_score,
        "performance_assessed": performance_assessed,
        "assessed_factors_count": len(assessed),
        "total_factors_count": len(factors),
        "methodology": (
            "Weighted score normalized strictly across assessed factors "
            "(Data Drift 30%, Performance 35% when labeled, Data Quality 15%, Service Availability 20%). "
            "Unlabeled performance is excluded rather than assumed healthy."
        ),
        "factors": factors,
    }


def list_all_model_health_scores(db: Session) -> list[dict[str, Any]]:
    """Compute transparent health scores for all active/recent model versions."""
    versions = list(
        db.scalars(select(ModelVersion).order_by(ModelVersion.created_at.desc()).limit(20))
    )
    return [compute_version_health_score(db, v) for v in versions]
