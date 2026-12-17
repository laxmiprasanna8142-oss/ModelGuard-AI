from datetime import datetime, timezone
from typing import Any

from fastapi import HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Alert, ModelVersion


def create_alert(
    db: Session,
    severity: str,
    category: str,
    title: str,
    message: str,
    model_version_id: int | None = None,
    model_id: int | None = None,
    alert_type: str | None = None,
    details: dict[str, Any] | None = None,
) -> Alert:
    """Persist a structured operational alert with model_id and alert_type."""
    resolved_model_id = model_id
    if resolved_model_id is None and model_version_id is not None:
        ver = db.get(ModelVersion, model_version_id)
        if ver:
            resolved_model_id = ver.model_id

    alert = Alert(
        severity=severity.upper(),
        category=category.upper(),
        alert_type=(alert_type or category).upper(),
        title=title,
        message=message,
        model_id=resolved_model_id,
        model_version_id=model_version_id,
        resolution_status="OPEN",
        details=details,
    )
    db.add(alert)
    db.commit()
    db.refresh(alert)
    return alert


def list_alerts(
    db: Session,
    severity: str | None = None,
    acknowledged: bool | None = None,
    resolution_status: str | None = None,
    limit: int = 100,
) -> list[Alert]:
    """List operational alerts newest first with optional filters."""
    stmt = select(Alert).order_by(Alert.created_at.desc()).limit(limit)
    if severity:
        stmt = stmt.where(Alert.severity == severity.upper())
    if acknowledged is not None:
        stmt = stmt.where(Alert.acknowledged.is_(acknowledged))
    if resolution_status:
        stmt = stmt.where(Alert.resolution_status == resolution_status.upper())
    return list(db.scalars(stmt))


def acknowledge_alert(
    db: Session,
    alert_id: int,
    acknowledged_by: int | None = None,
) -> Alert:
    """Mark an alert as acknowledged."""
    alert = db.get(Alert, alert_id)
    if not alert:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Alert {alert_id} not found.",
        )
    alert.acknowledged = True
    alert.acknowledged_by = acknowledged_by
    alert.acknowledged_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(alert)
    return alert


def resolve_alert(
    db: Session,
    alert_id: int,
    resolved_by: int | None = None,
    resolution_notes: str | None = None,
) -> Alert:
    """Mark an alert as RESOLVED and acknowledged."""
    alert = db.get(Alert, alert_id)
    if not alert:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Alert {alert_id} not found.",
        )
    now = datetime.now(timezone.utc)
    alert.resolution_status = "RESOLVED"
    alert.resolution_notes = resolution_notes
    alert.resolved_at = now
    alert.acknowledged = True
    alert.acknowledged_by = resolved_by
    alert.acknowledged_at = alert.acknowledged_at or now
    db.commit()
    db.refresh(alert)
    return alert
