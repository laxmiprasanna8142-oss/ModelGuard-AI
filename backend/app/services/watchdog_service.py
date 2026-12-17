from datetime import datetime, timedelta, timezone
import logging
import time
from typing import Any

from apscheduler.schedulers.background import BackgroundScheduler
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.models import (
    Deployment,
    DriftReport,
    MLModel,
    ModelVersion,
    PredictionRecord,
    RetrainingJob,
    TrainingJob,
    WatchdogExecutionHistory,
    WatchdogSettings,
)
from app.db.session import SessionLocal
from app.services.alert_service import create_alert
from app.services.deployment_service import deploy_model_version, get_loaded_bundle
from app.services.drift_service import run_drift_analysis
from app.services.performance_service import evaluate_live_performance
from app.services.retraining_service import (
    execute_retraining,
    is_retraining_in_progress,
    recover_stale_retraining_jobs,
)
from app.services.training_service import recover_stale_training_jobs

logger = logging.getLogger(__name__)

_scheduler: BackgroundScheduler | None = None
_JOB_ID = "modelguard_cloud_watchdog"

HEALTH_STATUS_RULES: list[dict[str, str]] = [
    {"status": "Healthy", "rule": "No drift, quality normal, 0 prediction errors, and live performance within threshold."},
    {"status": "Warning", "rule": "Moderate PSI (>= warning), missing value rate spike, or minor prediction errors."},
    {"status": "Drift Detected", "rule": "Statistical drift breached critical PSI or drift-share thresholds."},
    {"status": "Performance Degraded", "rule": "Labeled live performance dropped below baseline threshold."},
    {"status": "Retraining Required", "rule": "Drift or degradation breached trigger, awaiting permission or cooldown."},
    {"status": "Retraining in Progress", "rule": "Automatic retraining job is actively executing for this model."},
    {"status": "Recovery Verified", "rule": "Model recovered to healthy thresholds after prior drift, degradation, or retraining."},
    {"status": "Monitoring Failed", "rule": "Exception loading model artifact or executing monitoring checks."},
]


def get_or_create_watchdog_settings(db: Session) -> WatchdogSettings:
    """Fetch singleton WatchdogSettings row or initialize defaults from config."""
    cfg = db.get(WatchdogSettings, 1)
    if cfg:
        return cfg
    cfg = WatchdogSettings(
        id=1,
        enabled=settings.watchdog_enabled,
        interval_seconds=settings.watchdog_interval_seconds,
        min_incoming_records=10,
        allow_auto_retrain=True,
        retraining_approval_mode="auto",
        min_drifted_features_for_retrain=2,
        auto_rollback_on_failure=True,
        psi_warning_threshold=settings.drift_psi_warning_threshold,
        psi_critical_threshold=settings.drift_psi_critical_threshold,
        drift_share_threshold=settings.drift_share_trigger_threshold,
        performance_drop_threshold=settings.performance_drop_threshold,
        missing_rate_warning_threshold=0.05,
        cooldown_minutes=settings.retraining_cooldown_minutes,
        min_improvement_delta=settings.min_improvement_delta,
        min_labeled_samples_for_retraining=5,
        repeated_drift_windows_required=1,
        low_confidence_threshold=0.60,
        ood_rate_warning_threshold=0.15,
    )
    db.add(cfg)
    db.commit()
    db.refresh(cfg)
    return cfg


def _in_cooldown(cfg: WatchdogSettings, now: datetime) -> bool:
    if not cfg.last_retrained_at or cfg.cooldown_minutes <= 0:
        return False
    last = cfg.last_retrained_at
    if last.tzinfo is None:
        last = last.replace(tzinfo=timezone.utc)
    return (now - last) < timedelta(minutes=cfg.cooldown_minutes)


def _had_recent_incident(db: Session, model_version_id: int) -> bool:
    prev = db.scalar(
        select(WatchdogExecutionHistory)
        .where(WatchdogExecutionHistory.model_version_id == model_version_id)
        .order_by(WatchdogExecutionHistory.executed_at.desc())
        .limit(1)
    )
    if prev and prev.health_status in (
        "Drift Detected",
        "Performance Degraded",
        "Retraining Required",
        "Retraining in Progress",
        "Monitoring Failed",
    ):
        return True
    version = db.get(ModelVersion, model_version_id)
    return bool(version and version.parent_version_id is not None and prev is None)


def _inspect_single_deployment(
    db: Session,
    dep: Deployment,
    cfg: WatchdogSettings,
    now: datetime,
    force: bool,
) -> WatchdogExecutionHistory:
    """Run full health, quality, drift, error, and performance checks for one deployed model."""
    start = time.perf_counter()
    version = db.get(ModelVersion, dep.model_version_id)
    ml_model = db.get(MLModel, dep.model_id)
    model_label = f"{ml_model.name} ({version.version_tag})" if ml_model and version else f"Version #{dep.model_version_id}"

    try:
        if not version:
            raise RuntimeError(f"ModelVersion #{dep.model_version_id} missing from database.")

        # 1. Check deployed model availability (Joblib bundle)
        get_loaded_bundle(version)

        # 2. Check if retraining is already running for this model
        if is_retraining_in_progress(dep.model_id):
            elapsed = round((time.perf_counter() - start) * 1000.0, 2)
            rec = WatchdogExecutionHistory(
                model_version_id=version.id,
                model_name=model_label,
                health_status="Retraining in Progress",
                execution_duration_ms=elapsed,
                samples_checked=0,
                detected_issues=["Concurrent retraining lock active."],
                action_taken="Skipped (Retraining in Progress)",
                details={"model_id": dep.model_id},
            )
            db.add(rec)
            db.commit()
            db.refresh(rec)
            return rec

        # 3. Check incoming data availability
        preds = list(
            db.scalars(
                select(PredictionRecord)
                .where(PredictionRecord.model_version_id == version.id)
                .order_by(PredictionRecord.created_at.desc())
                .limit(200)
            )
        )
        if len(preds) < cfg.min_incoming_records:
            elapsed = round((time.perf_counter() - start) * 1000.0, 2)
            rec = WatchdogExecutionHistory(
                model_version_id=version.id,
                model_name=model_label,
                health_status="Healthy",
                execution_duration_ms=elapsed,
                samples_checked=len(preds),
                detected_issues=[],
                action_taken=f"Waiting for Minimum Incoming Records ({len(preds)}/{cfg.min_incoming_records})",
                details={"min_incoming_records": cfg.min_incoming_records},
            )
            db.add(rec)
            db.commit()
            db.refresh(rec)
            return rec

        # 4. Check prediction errors
        pred_errors = sum(
            1 for p in preds if p.status == "ERROR" or p.predicted_value is None
        )

        # 5. Run data drift detection & data quality checks
        drift_report = run_drift_analysis(
            db=db,
            model_version_id=version.id,
            window_size=200,
            psi_warning_threshold=cfg.psi_warning_threshold,
            psi_critical_threshold=cfg.psi_critical_threshold,
            drift_share_threshold=cfg.drift_share_threshold,
        )
        missing_delta = float(
            drift_report.missing_value_changes.get("overall_delta_pct", 0.0)
        ) / 100.0
        quality_warning = missing_delta >= cfg.missing_rate_warning_threshold

        # 6. Check performance when labeled outcomes are available
        perf_record = evaluate_live_performance(
            db=db,
            model_version_id=version.id,
            window_size=200,
            drop_threshold=cfg.performance_drop_threshold,
        )
        perf_degraded = perf_record.performance_degraded

        detected_issues: list[str] = []
        if drift_report.dataset_drift_detected:
            detected_issues.append(
                f"Data drift detected (max PSI={drift_report.max_psi:.3f}, affected={drift_report.affected_features})"
            )
        elif drift_report.max_psi >= cfg.psi_warning_threshold:
            detected_issues.append(
                f"Moderate PSI warning ({drift_report.max_psi:.3f} >= {cfg.psi_warning_threshold:.2f})"
            )

        if quality_warning:
            detected_issues.append(
                f"Data quality missing-rate increased by {missing_delta * 100:.2f}%"
            )
        if pred_errors > 0:
            detected_issues.append(f"{pred_errors} prediction error(s) in window")
        if perf_degraded:
            detected_issues.append(
                f"Live performance degraded ({perf_record.live_metric_value} vs baseline {perf_record.baseline_metric_value})"
            )

        # Alerts for detected conditions
        if drift_report.dataset_drift_detected:
            create_alert(
                db=db,
                severity="CRITICAL",
                category="DRIFT",
                alert_type="DATA_DRIFT_DETECTED",
                title=f"Watchdog: Drift Detected on {model_label}",
                message=detected_issues[0],
                model_id=dep.model_id,
                model_version_id=version.id,
                details={"feature_psi": drift_report.feature_psi},
            )
        if perf_degraded:
            create_alert(
                db=db,
                severity="CRITICAL",
                category="PERFORMANCE",
                alert_type="PERFORMANCE_DEGRADATION",
                title=f"Watchdog: Performance Degraded on {model_label}",
                message=(
                    f"Live metric {perf_record.live_metric_value} dropped below "
                    f"baseline {perf_record.baseline_metric_value}."
                ),
                model_id=dep.model_id,
                model_version_id=version.id,
            )
        if quality_warning or pred_errors > 0:
            create_alert(
                db=db,
                severity="WARNING",
                category="SYSTEM",
                title=f"Watchdog: Data/Prediction Warning on {model_label}",
                message="; ".join(detected_issues),
                model_version_id=version.id,
            )

        # 7. Determine exact Health Status & Corrective Action
        # Do not retrain just because 1 feature drifted (when model has >= 2 features)
        # Also verify repeated drift across monitoring windows if repeated_drift_windows_required > 1
        req_windows = max(1, int(getattr(cfg, "repeated_drift_windows_required", 1) or 1))
        recent_reports = list(
            db.scalars(
                select(DriftReport)
                .where(DriftReport.model_version_id == version.id)
                .order_by(DriftReport.created_at.desc())
                .limit(req_windows)
            )
        )
        consecutive_drift = (
            len(recent_reports) >= req_windows
            and all(bool(r.dataset_drift_detected) for r in recent_reports)
        )
        ood_flagged = bool(
            (drift_report.evidently_summary or {}).get("ood_summary", {}).get("ood_flagged", False)
        )
        if ood_flagged:
            ood_rate_val = (drift_report.evidently_summary or {}).get("ood_summary", {}).get("ood_rate", 0.0)
            detected_issues.append(f"Out-of-distribution anomaly rate elevated ({ood_rate_val * 100:.1f}%)")

        multi_feature_drift = (
            drift_report.dataset_drift_detected
            and consecutive_drift
            and (
                drift_report.total_columns_count < 2
                or len(drift_report.affected_features) >= cfg.min_drifted_features_for_retrain
            )
        )
        needs_retraining = perf_degraded or multi_feature_drift
        action_taken = "Healthy — No Action"
        details: dict[str, Any] = {
            "drift_report_id": drift_report.id,
            "monitoring_record_id": perf_record.id,
        }

        # Auto-rollback newly promoted model if it immediately degrades in production
        if (
            perf_degraded
            and cfg.auto_rollback_on_failure
            and version.parent_version_id is not None
        ):
            prior_stable = db.get(ModelVersion, version.parent_version_id)
            if prior_stable and prior_stable.status != "Rejected":
                deploy_model_version(
                    db=db,
                    model_version_id=prior_stable.id,
                    notes=f"Auto-rollback from {version.version_tag} due to live performance degradation",
                )
                health_status = "Performance Degraded"
                action_taken = f"Auto-Rolled Back to {prior_stable.version_tag}"
                details["rolled_back_to_version_id"] = prior_stable.id
                create_alert(
                    db=db,
                    severity="CRITICAL",
                    category="DEPLOYMENT",
                    alert_type="ROLLBACK_EXECUTED",
                    title=f"Auto-Rollback Executed for {model_label}",
                    message=(
                        f"Newly deployed {version.version_tag} degraded in production; "
                        f"restored stable version {prior_stable.version_tag}."
                    ),
                    model_id=dep.model_id,
                    model_version_id=prior_stable.id,
                )
            else:
                health_status = "Performance Degraded"
                action_taken = "Performance Degraded (No Rollback Target)"
        elif needs_retraining:
            if not cfg.allow_auto_retrain:
                health_status = "Retraining Required"
                action_taken = "Retraining Required (Auto-Retrain Disabled)"
                create_alert(
                    db=db,
                    severity="WARNING",
                    category="RETRAINING",
                    title=f"Retraining Required for {model_label}",
                    message="Multi-feature drift or degradation detected while automatic retraining is disabled.",
                    model_version_id=version.id,
                )
            elif _in_cooldown(cfg, now) and not force:
                health_status = (
                    "Performance Degraded" if perf_degraded else "Drift Detected"
                )
                action_taken = "Alert Raised (Retraining Cooldown Active)"
            else:
                trigger_reason = "; ".join(detected_issues)
                retrain_job = execute_retraining(
                    db=db,
                    model_id=dep.model_id,
                    trigger_reason=trigger_reason,
                    min_improvement_delta=cfg.min_improvement_delta,
                    trigger_source="watchdog_auto",
                    approval_mode=cfg.retraining_approval_mode,
                )
                cfg.last_retrained_at = now
                details["retraining_job_id"] = retrain_job.id
                details["promoted"] = retrain_job.promoted
                if retrain_job.status == "PENDING_LABELED_DATA":
                    health_status = "Retraining Required"
                    action_taken = "Retraining Pending Labeled Data"
                elif retrain_job.status == "AWAITING_APPROVAL":
                    health_status = "Retraining Required"
                    action_taken = f"Challenger Ready — Awaiting Approval (Job #{retrain_job.id})"
                elif retrain_job.promoted:
                    health_status = "Recovery Verified"
                    action_taken = f"Auto-Retrained & Promoted (Job #{retrain_job.id})"
                else:
                    health_status = (
                        "Performance Degraded" if perf_degraded else "Drift Detected"
                    )
                    action_taken = f"Auto-Retrain Rejected by Gate (Job #{retrain_job.id})"
        elif drift_report.dataset_drift_detected:
            health_status = "Drift Detected"
            action_taken = "Single-Feature Drift Logged — Retraining Not Triggered"
        elif drift_report.max_psi >= cfg.psi_warning_threshold or quality_warning or pred_errors > 0 or ood_flagged:
            health_status = "Warning"
            action_taken = "Warning Alert Logged — Monitoring Continues"
        elif _had_recent_incident(db, version.id):
            health_status = "Recovery Verified"
            action_taken = "Recovery Verified — Metrics Returned to Healthy Baseline"
        else:
            health_status = "Healthy"

        elapsed = round((time.perf_counter() - start) * 1000.0, 2)
        history = WatchdogExecutionHistory(
            model_version_id=version.id,
            model_name=model_label,
            health_status=health_status,
            execution_duration_ms=elapsed,
            samples_checked=len(preds),
            drift_detected=drift_report.dataset_drift_detected,
            max_psi=drift_report.max_psi,
            drift_results={
                "drift_share": drift_report.drift_share,
                "max_psi": drift_report.max_psi,
                "affected_features": drift_report.affected_features,
            },
            performance_degraded=perf_degraded,
            performance_results={
                "status": perf_record.performance_status,
                "labeled_count": perf_record.labeled_count,
                "baseline_metric": perf_record.baseline_metric_value,
                "live_metric": perf_record.live_metric_value,
            },
            data_quality_summary=drift_report.missing_value_changes,
            prediction_errors_count=pred_errors,
            detected_issues=detected_issues,
            action_taken=action_taken,
            details=details,
        )
        db.add(history)
        db.commit()
        db.refresh(history)
        return history

    except Exception as exc:
        logger.exception("Cloud Watchdog failed monitoring %s: %s", model_label, exc)
        elapsed = round((time.perf_counter() - start) * 1000.0, 2)
        create_alert(
            db=db,
            severity="CRITICAL",
            category="SYSTEM",
            alert_type="WATCHDOG_FAILURE",
            title=f"Watchdog Monitoring Failed for {model_label}",
            message=str(exc),
            model_id=dep.model_id,
            model_version_id=dep.model_version_id,
        )
        history = WatchdogExecutionHistory(
            model_version_id=dep.model_version_id,
            model_name=model_label,
            health_status="Monitoring Failed",
            execution_duration_ms=elapsed,
            samples_checked=0,
            detected_issues=[str(exc)],
            action_taken="Monitoring Failed — Isolated Error Logged",
            error_message=str(exc),
            details={"model_id": dep.model_id},
        )
        db.add(history)
        db.commit()
        db.refresh(history)
        return history


def run_watchdog_cycle(db: Session, force: bool = False) -> list[WatchdogExecutionHistory]:
    """Execute one Cloud Watchdog cycle across ALL active deployed models."""
    cfg = get_or_create_watchdog_settings(db)
    now = datetime.now(timezone.utc)
    cfg.last_checked_at = now
    db.commit()

    if not cfg.enabled and not force:
        history = WatchdogExecutionHistory(
            model_name="System",
            health_status="Healthy",
            samples_checked=0,
            action_taken="Skipped (Watchdog Paused)",
            details={"enabled": False},
        )
        db.add(history)
        db.commit()
        db.refresh(history)
        return [history]

    active_deployments = list(
        db.scalars(select(Deployment).where(Deployment.is_active.is_(True)))
    )
    if not active_deployments:
        history = WatchdogExecutionHistory(
            model_name="System",
            health_status="Healthy",
            samples_checked=0,
            action_taken="Idle (No Active Deployments)",
            details={},
        )
        db.add(history)
        db.commit()
        db.refresh(history)
        return [history]

    histories: list[WatchdogExecutionHistory] = []
    for dep in active_deployments:
        histories.append(_inspect_single_deployment(db, dep, cfg, now, force))
    return histories


def _scheduled_watchdog_job() -> None:
    db = SessionLocal()
    try:
        run_watchdog_cycle(db)
    except Exception as exc:
        logger.exception("Watchdog scheduled cycle failed: %s", exc)
    finally:
        db.close()


def is_scheduler_running() -> bool:
    """Return True if APScheduler is running and the Watchdog job is registered."""
    return bool(_scheduler is not None and _scheduler.running and _scheduler.get_job(_JOB_ID))


def get_scheduled_job_count() -> int:
    """Return number of registered Watchdog jobs (must never exceed 1)."""
    if _scheduler is None:
        return 0
    return len(_scheduler.get_jobs())


def start_watchdog_scheduler(db_session_factory: Any = SessionLocal) -> None:
    """Start APScheduler using persisted WatchdogSettings and recover interrupted jobs."""
    global _scheduler
    interval = settings.watchdog_interval_seconds
    enabled = settings.watchdog_enabled

    db = db_session_factory()
    try:
        recover_stale_retraining_jobs(db)
        recover_stale_training_jobs(db)
        cfg = get_or_create_watchdog_settings(db)
        interval = cfg.interval_seconds
        enabled = cfg.enabled
    except Exception as exc:
        logger.warning("Could not load persisted Watchdog settings on startup: %s", exc)
    finally:
        db.close()

    if _scheduler is not None and _scheduler.running:
        reschedule_watchdog(interval, enabled)
        return

    _scheduler = BackgroundScheduler(timezone="UTC")
    _scheduler.add_job(
        _scheduled_watchdog_job,
        "interval",
        seconds=interval,
        id=_JOB_ID,
        replace_existing=True,
        max_instances=1,
        coalesce=True,
    )
    _scheduler.start()
    if not enabled:
        _scheduler.pause_job(_JOB_ID)
    logger.info(
        "Cloud Watchdog APScheduler started (enabled=%s, interval=%ss).",
        enabled,
        interval,
    )


def stop_watchdog_scheduler() -> None:
    """Shut down APScheduler cleanly."""
    global _scheduler
    if _scheduler is not None:
        _scheduler.shutdown(wait=False)
        _scheduler = None


def reschedule_watchdog(interval_seconds: int, enabled: bool) -> None:
    """Update live APScheduler interval or pause/resume state without duplicate jobs."""
    if _scheduler is None:
        return
    if _scheduler.get_job(_JOB_ID):
        _scheduler.reschedule_job(_JOB_ID, trigger="interval", seconds=interval_seconds)
        if enabled:
            _scheduler.resume_job(_JOB_ID)
        else:
            _scheduler.pause_job(_JOB_ID)
    elif enabled:
        _scheduler.add_job(
            _scheduled_watchdog_job,
            "interval",
            seconds=interval_seconds,
            id=_JOB_ID,
            replace_existing=True,
            max_instances=1,
            coalesce=True,
        )


def list_watchdog_history(db: Session, limit: int = 50) -> list[WatchdogExecutionHistory]:
    """List Cloud Watchdog execution history newest first."""
    return list(
        db.scalars(
            select(WatchdogExecutionHistory)
            .order_by(WatchdogExecutionHistory.executed_at.desc())
            .limit(limit)
        )
    )


def get_background_jobs_summary(db: Session) -> dict[str, Any]:
    """Return scheduled APScheduler jobs alongside active/recent training & retraining jobs."""
    scheduled_jobs: list[dict[str, Any]] = []
    if _scheduler is not None:
        for job in _scheduler.get_jobs():
            next_run = getattr(job, "next_run_time", None)
            scheduled_jobs.append(
                {
                    "id": job.id,
                    "name": job.name,
                    "trigger": str(job.trigger),
                    "next_run_time": next_run.isoformat() if next_run else None,
                    "state": "SCHEDULED" if next_run is not None else "PAUSED",
                }
            )

    training_jobs = [
        {
            "id": j.id,
            "job_type": "Training",
            "name": f"{j.model_name} ({j.algorithm})",
            "status": j.status,
            "created_at": j.created_at.isoformat(),
            "completed_at": j.completed_at.isoformat() if j.completed_at else None,
            "error_message": j.error_message,
        }
        for j in db.scalars(select(TrainingJob).order_by(TrainingJob.created_at.desc()).limit(15))
    ]
    retraining_jobs = [
        {
            "id": r.id,
            "job_type": "Retraining",
            "name": f"Model #{r.model_id}: {r.trigger_reason}",
            "status": r.status,
            "created_at": r.started_at.isoformat(),
            "completed_at": r.completed_at.isoformat() if r.completed_at else None,
            "promoted": r.promoted,
        }
        for r in db.scalars(select(RetrainingJob).order_by(RetrainingJob.started_at.desc()).limit(15))
    ]

    return {
        "scheduler_running": is_scheduler_running(),
        "scheduled_jobs": scheduled_jobs,
        "training_jobs": training_jobs,
        "retraining_jobs": retraining_jobs,
    }
