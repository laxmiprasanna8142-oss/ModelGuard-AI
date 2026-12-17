from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.db.models import User
from app.db.session import get_db
from app.schemas.api import AlertResolveRequest, AlertResponse
from app.services.alert_service import acknowledge_alert, list_alerts, resolve_alert
from app.services.auth_service import get_optional_user

router = APIRouter(prefix="/alerts", tags=["Alerts"])


@router.get("", response_model=list[AlertResponse], summary="View operational alerts")
def get_alerts(
    severity: str | None = Query(default=None),
    acknowledged: bool | None = Query(default=None),
    resolution_status: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
    db: Session = Depends(get_db),
    _: User | None = Depends(get_optional_user),
) -> list[AlertResponse]:
    """List alerts ordered newest first with severity, ack, and resolution filters."""
    return [
        AlertResponse.model_validate(a)
        for a in list_alerts(
            db,
            severity=severity,
            acknowledged=acknowledged,
            resolution_status=resolution_status,
            limit=limit,
        )
    ]


@router.post("/{alert_id}/acknowledge", response_model=AlertResponse, summary="Acknowledge an alert")
def ack_alert(
    alert_id: int,
    db: Session = Depends(get_db),
    current_user: User | None = Depends(get_optional_user),
) -> AlertResponse:
    """Mark a specific alert as acknowledged."""
    alert = acknowledge_alert(
        db=db,
        alert_id=alert_id,
        acknowledged_by=current_user.id if current_user else None,
    )
    return AlertResponse.model_validate(alert)


@router.post("/{alert_id}/resolve", response_model=AlertResponse, summary="Mark an alert as resolved")
def resolve_alert_endpoint(
    alert_id: int,
    payload: AlertResolveRequest | None = None,
    db: Session = Depends(get_db),
    current_user: User | None = Depends(get_optional_user),
) -> AlertResponse:
    """Mark a specific alert as RESOLVED with optional resolution notes."""
    alert = resolve_alert(
        db=db,
        alert_id=alert_id,
        resolved_by=current_user.id if current_user else None,
        resolution_notes=payload.resolution_notes if payload else None,
    )
    return AlertResponse.model_validate(alert)
