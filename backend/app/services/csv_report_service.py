import csv
import io
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import (
    Alert,
    DriftReport,
    MLModel,
    ModelVersion,
    PredictionRecord,
    WatchdogExecutionHistory,
)
from app.services.health_score_service import compute_version_health_score


def generate_csv_report(
    db: Session,
    report_type: str = "overview",
    model_id: int | None = None,
) -> tuple[str, str]:
    """Generate a downloadable CSV monitoring or model audit report."""
    rtype = report_type.strip().lower()
    buf = io.StringIO()
    writer = csv.writer(buf)

    if rtype == "drift":
        writer.writerow(
            [
                "report_id",
                "model_version_id",
                "dataset_drift_detected",
                "drift_share",
                "max_psi",
                "drifted_columns_count",
                "total_columns_count",
                "affected_features",
                "created_at",
            ]
        )
        stmt = select(DriftReport).order_by(DriftReport.created_at.desc())
        if model_id is not None:
            v_ids = list(db.scalars(select(ModelVersion.id).where(ModelVersion.model_id == model_id)))
            if v_ids:
                stmt = stmt.where(DriftReport.model_version_id.in_(v_ids))
        for r in db.scalars(stmt.limit(500)):
            writer.writerow(
                [
                    r.id,
                    r.model_version_id,
                    r.dataset_drift_detected,
                    round(r.drift_share, 4),
                    round(r.max_psi, 4),
                    r.drifted_columns_count,
                    r.total_columns_count,
                    "; ".join(r.affected_features or []),
                    r.created_at.isoformat(),
                ]
            )
        return buf.getvalue(), "modelguard_drift_reports.csv"

    if rtype == "predictions":
        writer.writerow(
            [
                "prediction_id",
                "model_version_id",
                "predicted_value",
                "actual_value",
                "is_labeled",
                "latency_ms",
                "status",
                "created_at",
            ]
        )
        stmt = select(PredictionRecord).order_by(PredictionRecord.created_at.desc())
        if model_id is not None:
            v_ids = list(db.scalars(select(ModelVersion.id).where(ModelVersion.model_id == model_id)))
            if v_ids:
                stmt = stmt.where(PredictionRecord.model_version_id.in_(v_ids))
        for p in db.scalars(stmt.limit(1000)):
            writer.writerow(
                [
                    p.id,
                    p.model_version_id,
                    p.predicted_value,
                    p.actual_value,
                    p.is_labeled,
                    p.latency_ms,
                    p.status,
                    p.created_at.isoformat(),
                ]
            )
        return buf.getvalue(), "modelguard_predictions_audit.csv"

    if rtype == "alerts":
        writer.writerow(
            [
                "alert_id",
                "model_id",
                "model_version_id",
                "alert_type",
                "severity",
                "category",
                "title",
                "resolution_status",
                "acknowledged",
                "created_at",
                "resolved_at",
            ]
        )
        stmt = select(Alert).order_by(Alert.created_at.desc())
        if model_id is not None:
            stmt = stmt.where(Alert.model_id == model_id)
        for a in db.scalars(stmt.limit(500)):
            writer.writerow(
                [
                    a.id,
                    a.model_id,
                    a.model_version_id,
                    a.alert_type,
                    a.severity,
                    a.category,
                    a.title,
                    a.resolution_status,
                    a.acknowledged,
                    a.created_at.isoformat(),
                    a.resolved_at.isoformat() if a.resolved_at else "",
                ]
            )
        return buf.getvalue(), "modelguard_incidents.csv"

    if rtype == "watchdog":
        writer.writerow(
            [
                "tick_id",
                "model_version_id",
                "model_name",
                "health_status",
                "samples_checked",
                "drift_detected",
                "max_psi",
                "action_taken",
                "execution_duration_ms",
                "error_message",
                "executed_at",
            ]
        )
        for w in db.scalars(
            select(WatchdogExecutionHistory).order_by(WatchdogExecutionHistory.executed_at.desc()).limit(500)
        ):
            writer.writerow(
                [
                    w.id,
                    w.model_version_id,
                    w.model_name,
                    w.health_status,
                    w.samples_checked,
                    w.drift_detected,
                    w.max_psi,
                    w.action_taken,
                    w.execution_duration_ms,
                    w.error_message or "",
                    w.executed_at.isoformat(),
                ]
            )
        return buf.getvalue(), "modelguard_watchdog_history.csv"

    # Default: "overview" / "models" fleet summary CSV
    model_map = {m.id: m for m in db.scalars(select(MLModel))}
    writer.writerow(
        [
            "model_id",
            "model_name",
            "version_id",
            "version_tag",
            "algorithm",
            "task_type",
            "status",
            "primary_metric_name",
            "primary_metric_value",
            "health_score",
            "performance_assessed",
            "training_duration_ms",
            "created_at",
        ]
    )
    stmt = select(ModelVersion).order_by(ModelVersion.created_at.desc())
    if model_id is not None:
        stmt = stmt.where(ModelVersion.model_id == model_id)
    for ver in db.scalars(stmt.limit(500)):
        mod = model_map.get(ver.model_id)
        hs = compute_version_health_score(db, ver)
        writer.writerow(
            [
                ver.model_id,
                mod.name if mod else f"Model #{ver.model_id}",
                ver.id,
                ver.version_tag,
                ver.algorithm,
                ver.task_type,
                ver.status,
                ver.primary_metric_name,
                round(ver.primary_metric_value, 6) if ver.primary_metric_value is not None else "N/A",
                hs["overall_score"] if hs["overall_score"] is not None else "Unassessed",
                hs["performance_assessed"],
                round(ver.training_duration_ms, 2),
                ver.created_at.isoformat(),
            ]
        )
    return buf.getvalue(), "modelguard_models_health_audit.csv"
