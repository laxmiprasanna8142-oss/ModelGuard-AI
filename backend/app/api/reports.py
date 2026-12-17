import json
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import Response
from sqlalchemy.orm import Session

from app.db.models import User
from app.db.session import get_db
from app.schemas.api import DriftReportResponse
from app.services.auth_service import get_optional_user
from app.services.csv_report_service import generate_csv_report
from app.services.drift_service import get_drift_report, list_drift_reports
from app.services.pdf_report_service import generate_comprehensive_pdf_bytes

router = APIRouter(prefix="/reports", tags=["Reports"])


@router.get("", response_model=list[DriftReportResponse], summary="Retrieve monitoring & drift reports")
def get_reports(
    db: Session = Depends(get_db),
    _: User | None = Depends(get_optional_user),
) -> list[DriftReportResponse]:
    """List persisted drift and monitoring reports."""
    return [DriftReportResponse.model_validate(r) for r in list_drift_reports(db, limit=100)]


@router.get("/pdf", summary="Generate and download comprehensive PDF audit report")
def download_comprehensive_pdf(
    model_id: int | None = Query(default=None),
    db: Session = Depends(get_db),
    _: User | None = Depends(get_optional_user),
) -> Response:
    """Generate a PDF containing model, dataset, training, deployment, drift, performance, retraining, watchdog, and alerts."""
    pdf_bytes = generate_comprehensive_pdf_bytes(db, model_id=model_id)
    filename = f"modelguard_report_model_{model_id}.pdf" if model_id else "modelguard_full_report.pdf"
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.get("/csv", summary="Generate and download CSV monitoring report")
def download_csv_report(
    report_type: str = Query(
        default="overview",
        pattern="^(overview|models|drift|predictions|alerts|watchdog)$",
    ),
    model_id: int | None = Query(default=None),
    db: Session = Depends(get_db),
    _: User | None = Depends(get_optional_user),
) -> Response:
    """Export tabular CSV monitoring reports across models, drift, predictions, alerts, or Watchdog."""
    csv_text, filename = generate_csv_report(db, report_type=report_type, model_id=model_id)
    return Response(
        content=csv_text,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.get("/{report_id}", response_model=DriftReportResponse, summary="Get report metadata")
def get_report(
    report_id: int,
    db: Session = Depends(get_db),
    _: User | None = Depends(get_optional_user),
) -> DriftReportResponse:
    """Fetch a single report record."""
    return DriftReportResponse.model_validate(get_drift_report(db, report_id))


@router.get("/{report_id}/download", summary="Download drift report JSON")
def download_report(
    report_id: int,
    db: Session = Depends(get_db),
    _: User | None = Depends(get_optional_user),
) -> Response:
    """Download the serialized JSON drift report snapshot."""
    report = get_drift_report(db, report_id)
    if report.report_path and Path(report.report_path).exists():
        content = Path(report.report_path).read_text(encoding="utf-8")
    else:
        content = json.dumps(
            {
                "id": report.id,
                "model_version_id": report.model_version_id,
                "dataset_drift_detected": report.dataset_drift_detected,
                "drift_share": report.drift_share,
                "max_psi": report.max_psi,
                "feature_psi": report.feature_psi,
                "evidently_summary": report.evidently_summary,
            },
            indent=2,
        )
    if not content:
        raise HTTPException(status_code=404, detail="Report payload is empty.")
    return Response(
        content=content,
        media_type="application/json",
        headers={"Content-Disposition": f'attachment; filename="drift_report_{report.id}.json"'},
    )
