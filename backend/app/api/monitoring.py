from fastapi import APIRouter, Depends, File, Form, Query, UploadFile
from sqlalchemy.orm import Session

from app.db.models import User
from app.db.session import get_db
from app.schemas.api import (
    DriftReportResponse,
    DriftRunRequest,
    IncomingSimulateRequest,
    MonitoringRecordResponse,
    UnexpectedDataEventResponse,
)
from app.services.auth_service import get_optional_user
from app.services.drift_service import (
    get_drift_report,
    list_drift_reports,
    run_drift_analysis,
)
from app.services.health_score_service import list_all_model_health_scores
from app.services.incoming_data_service import (
    get_data_source_separation,
    ingest_incoming_batch_csv,
    simulate_incoming_stream,
)
from app.services.performance_service import (
    evaluate_live_performance,
    list_monitoring_records,
)
from app.services.report_service import get_dashboard_overview
from app.services.unexpected_data_service import list_unexpected_events

router = APIRouter(prefix="/monitoring", tags=["Monitoring & Drift Detection"])


@router.get("/overview", summary="Get aggregated dashboard KPIs and health overview")
def monitoring_overview(
    db: Session = Depends(get_db),
    _: User | None = Depends(get_optional_user),
) -> dict:
    """Return real-time KPIs, model health overview, and monitoring trend points."""
    return get_dashboard_overview(db)


@router.get("/health-scores", summary="Get transparent factor-based health scores for models")
def health_scores(
    db: Session = Depends(get_db),
    _: User | None = Depends(get_optional_user),
) -> list[dict]:
    """Return factor-level model health scores without fabricating unlabeled performance."""
    return list_all_model_health_scores(db)


@router.get("/data-sources", summary="Inspect reference dataset vs incoming production data")
def data_sources(
    model_version_id: int | None = Query(default=None),
    db: Session = Depends(get_db),
    _: User | None = Depends(get_optional_user),
) -> dict:
    """Clearly distinguish the training reference dataset from incoming production records."""
    return get_data_source_separation(db, model_version_id=model_version_id)


@router.post("/incoming/upload", status_code=201, summary="Upload incoming production CSV batch")
def upload_incoming_batch(
    file: UploadFile = File(...),
    model_version_id: int | None = Form(default=None),
    db: Session = Depends(get_db),
    _: User | None = Depends(get_optional_user),
) -> dict:
    """Ingest incoming production CSV data, generate predictions, and log optional ground truth."""
    return ingest_incoming_batch_csv(
        db=db,
        file=file,
        model_version_id=model_version_id,
    )


@router.post("/incoming/simulate", status_code=201, summary="Simulate incoming production stream")
def simulate_incoming(
    payload: IncomingSimulateRequest,
    db: Session = Depends(get_db),
    _: User | None = Depends(get_optional_user),
) -> dict:
    """Generate a clearly marked simulated production stream (none, moderate, or severe drift)."""
    return simulate_incoming_stream(
        db=db,
        model_version_id=payload.model_version_id,
        n_samples=payload.n_samples,
        drift_intensity=payload.drift_intensity,
        include_labels=payload.include_labels,
    )


@router.post("/drift/run", response_model=DriftReportResponse, status_code=201, summary="Run Evidently + PSI drift check")
def run_drift(
    payload: DriftRunRequest,
    db: Session = Depends(get_db),
    _: User | None = Depends(get_optional_user),
) -> DriftReportResponse:
    """Execute drift detection comparing reference baseline against recent predictions."""
    report = run_drift_analysis(
        db=db,
        model_version_id=payload.model_version_id,
        window_size=payload.window_size,
    )
    return DriftReportResponse.model_validate(report)


@router.get("/drift/reports", response_model=list[DriftReportResponse], summary="Retrieve drift reports")
def get_drift_reports(
    model_version_id: int | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    db: Session = Depends(get_db),
    _: User | None = Depends(get_optional_user),
) -> list[DriftReportResponse]:
    """List persisted Evidently and PSI drift reports."""
    return [
        DriftReportResponse.model_validate(r)
        for r in list_drift_reports(db, model_version_id=model_version_id, limit=limit)
    ]


@router.get("/drift/reports/{report_id}", response_model=DriftReportResponse, summary="Get single drift report")
def get_drift_report_detail(
    report_id: int,
    db: Session = Depends(get_db),
    _: User | None = Depends(get_optional_user),
) -> DriftReportResponse:
    """Fetch full details of a drift report."""
    return DriftReportResponse.model_validate(get_drift_report(db, report_id))


@router.post("/performance/run", response_model=MonitoringRecordResponse, status_code=201, summary="Run live performance evaluation")
def run_performance_check(
    payload: DriftRunRequest,
    db: Session = Depends(get_db),
    _: User | None = Depends(get_optional_user),
) -> MonitoringRecordResponse:
    """Evaluate rolling live performance metrics on labeled production predictions."""
    record = evaluate_live_performance(
        db=db,
        model_version_id=payload.model_version_id,
        window_size=payload.window_size,
    )
    return MonitoringRecordResponse.model_validate(record)


@router.get("/records", response_model=list[MonitoringRecordResponse], summary="Retrieve monitoring records")
def get_monitoring_records(
    model_version_id: int | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
    db: Session = Depends(get_db),
    _: User | None = Depends(get_optional_user),
) -> list[MonitoringRecordResponse]:
    """List periodic monitoring records."""
    return [
        MonitoringRecordResponse.model_validate(r)
        for r in list_monitoring_records(db, model_version_id=model_version_id, limit=limit)
    ]


@router.get(
    "/unexpected-events",
    response_model=list[UnexpectedDataEventResponse],
    summary="List unexpected data, OOD, schema, and confidence detection events",
)
def get_unexpected_events(
    model_version_id: int | None = Query(default=None),
    event_status: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
    db: Session = Depends(get_db),
    _: User | None = Depends(get_optional_user),
) -> list[UnexpectedDataEventResponse]:
    """List persisted unexpected-data classification events newest first."""
    return [
        UnexpectedDataEventResponse.model_validate(e)
        for e in list_unexpected_events(
            db,
            model_version_id=model_version_id,
            event_status=event_status,
            limit=limit,
        )
    ]
