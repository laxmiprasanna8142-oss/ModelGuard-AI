from datetime import datetime, timezone
from typing import Any

from fpdf import FPDF, XPos, YPos
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import (
    Alert,
    Dataset,
    Deployment,
    DriftReport,
    MLModel,
    ModelVersion,
    MonitoringRecord,
    RetrainingJob,
    WatchdogExecutionHistory,
)
from app.services.health_score_service import compute_version_health_score


def _safe_text(value: Any, max_len: int = 220) -> str:
    text = str(value if value is not None else "-")
    latin = text.encode("latin-1", errors="replace").decode("latin-1")
    return latin[:max_len] + ("..." if len(latin) > max_len else "")


class _ModelGuardPDF(FPDF):
    def header(self) -> None:
        self.set_x(self.l_margin)
        self.set_font("Helvetica", "B", 13)
        self.cell(
            0,
            8,
            "ModelGuard AI - Comprehensive MLOps Audit Report",
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )
        self.set_font("Helvetica", "", 9)
        self.cell(
            0,
            5,
            f"Generated UTC: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}",
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )
        self.ln(2)

    def section_title(self, title: str) -> None:
        self.ln(3)
        self.set_x(self.l_margin)
        self.set_font("Helvetica", "B", 11)
        self.set_fill_color(235, 238, 245)
        self.cell(
            0,
            7,
            _safe_text(title, 90),
            fill=True,
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )
        self.set_font("Helvetica", "", 9)
        self.ln(1)

    def kv_line(self, key: str, value: Any) -> None:
        self.set_x(self.l_margin)
        self.set_font("Helvetica", "B", 9)
        self.multi_cell(
            w=self.epw,
            h=5,
            text=f"{_safe_text(key, 45)}: {_safe_text(value, 220)}",
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )


def generate_comprehensive_pdf_bytes(
    db: Session,
    model_id: int | None = None,
) -> bytes:
    """Build a multi-section PDF report containing all required ModelGuard AI audit areas."""
    pdf = _ModelGuardPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    models_stmt = select(MLModel).order_by(MLModel.created_at.desc())
    if model_id is not None:
        models_stmt = models_stmt.where(MLModel.id == model_id)
    models = list(db.scalars(models_stmt))

    versions_stmt = select(ModelVersion).order_by(ModelVersion.created_at.desc())
    if model_id is not None:
        versions_stmt = versions_stmt.where(ModelVersion.model_id == model_id)
    versions = list(db.scalars(versions_stmt))
    version_ids = [v.id for v in versions]

    datasets = list(db.scalars(select(Dataset).order_by(Dataset.created_at.desc())))

    # 1. Model Information
    pdf.section_title("1. Model Information")
    if not models:
        pdf.kv_line("Models", "No ML models registered yet.")
    else:
        for m in models[:10]:
            ds_label = f"Dataset #{m.dataset_id}" if m.dataset_id is not None else "External / Imported"
            pdf.kv_line(f"Model #{m.id}", f"{m.name} | Origin: {m.origin} | Task: {m.task_type} | {ds_label}")

    # 2. Dataset Information
    pdf.section_title("2. Dataset Information")
    if not datasets:
        pdf.kv_line("Datasets", "No datasets uploaded yet.")
    else:
        for d in datasets[:10]:
            pdf.kv_line(
                f"Dataset #{d.id}",
                f"{d.name} ({d.filename}) | Rows: {d.row_count} | Features: {d.feature_count} | Target: {d.target_column or 'Unset'} | Status: {d.preprocessing_status}",
            )

    # 3. Training Metrics & Model Version Comparison
    pdf.section_title("3. Training Metrics & Model Version Comparison")
    if not versions:
        pdf.kv_line("Versions", "No trained model versions available.")
    else:
        for v in versions[:15]:
            health = compute_version_health_score(db, v)
            score_str = f"{health['overall_score']}/100" if health["overall_score"] is not None else "N/A"
            perf_note = "" if health["performance_assessed"] else " [Perf Pending Labels]"
            metric_str = (
                f"{v.primary_metric_name}={v.primary_metric_value:.4f}"
                if v.primary_metric_value is not None
                else f"{v.primary_metric_name}=N/A"
            )
            pdf.kv_line(
                f"{v.version_tag} (#{v.id})",
                f"[{v.origin}] {v.algorithm} | {metric_str} | Duration={v.training_duration_ms:.1f}ms | Status={v.status} | Health={score_str}{perf_note}",
            )

    # 4. Deployment Status
    pdf.section_title("4. Deployment Status")
    dep_stmt = select(Deployment).order_by(Deployment.deployed_at.desc())
    if model_id is not None:
        dep_stmt = dep_stmt.where(Deployment.model_id == model_id)
    deployments = list(db.scalars(dep_stmt.limit(15)))
    if not deployments:
        pdf.kv_line("Deployments", "No deployments recorded.")
    else:
        for dep in deployments:
            pdf.kv_line(
                f"Deployment #{dep.id}",
                f"Model #{dep.model_id} Version #{dep.model_version_id} | Active={dep.is_active} | Notes={dep.notes or '-'}",
            )

    # 5. Drift Analysis
    pdf.section_title("5. Data Drift Analysis (Evidently + PSI)")
    drift_stmt = select(DriftReport).order_by(DriftReport.created_at.desc())
    if version_ids:
        drift_stmt = drift_stmt.where(DriftReport.model_version_id.in_(version_ids))
    drift_reports = list(db.scalars(drift_stmt.limit(15)))
    if not drift_reports:
        pdf.kv_line("Drift Reports", "No drift checks executed yet.")
    else:
        for dr in drift_reports:
            pdf.kv_line(
                f"Report #{dr.id}",
                f"Version #{dr.model_version_id} | Drift={dr.dataset_drift_detected} | MaxPSI={dr.max_psi:.3f} | Share={dr.drift_share:.2f} | Affected={dr.affected_features}",
            )

    # 6. Performance Monitoring
    pdf.section_title("6. Live Performance Monitoring")
    mon_stmt = select(MonitoringRecord).order_by(MonitoringRecord.created_at.desc())
    if version_ids:
        mon_stmt = mon_stmt.where(MonitoringRecord.model_version_id.in_(version_ids))
    mon_records = list(db.scalars(mon_stmt.limit(15)))
    if not mon_records:
        pdf.kv_line("Performance", "No monitoring snapshots recorded yet.")
    else:
        for mr in mon_records:
            perf_val = (
                f"{mr.live_metric_value:.4f} (base {mr.baseline_metric_value:.4f})"
                if mr.performance_status == "AVAILABLE" and mr.live_metric_value is not None
                else mr.performance_status
            )
            pdf.kv_line(
                f"Snapshot #{mr.id}",
                f"Version #{mr.model_version_id} | Labeled={mr.labeled_count}/{mr.window_size} | Live={perf_val} | Degraded={mr.performance_degraded}",
            )

    # 7. Retraining History
    pdf.section_title("7. Retraining History & Champion-Challenger Gate")
    ret_stmt = select(RetrainingJob).order_by(RetrainingJob.started_at.desc())
    if model_id is not None:
        ret_stmt = ret_stmt.where(RetrainingJob.model_id == model_id)
    retrain_jobs = list(db.scalars(ret_stmt.limit(15)))
    if not retrain_jobs:
        pdf.kv_line("Retraining", "No retraining runs executed yet.")
    else:
        for rj in retrain_jobs:
            pdf.kv_line(
                f"Job #{rj.id}",
                f"Status={rj.status} | Promoted={rj.promoted} | Champ=#{rj.champion_version_id} vs Chal=#{rj.challenger_version_id or '-'} | Reason={rj.trigger_reason}",
            )

    # 8. Watchdog Activities
    pdf.section_title("8. Cloud Watchdog Activities")
    wd_stmt = select(WatchdogExecutionHistory).order_by(WatchdogExecutionHistory.executed_at.desc())
    if version_ids:
        wd_stmt = wd_stmt.where(WatchdogExecutionHistory.model_version_id.in_(version_ids))
    wd_rows = list(db.scalars(wd_stmt.limit(15)))
    if not wd_rows:
        pdf.kv_line("Watchdog", "No Watchdog inspections recorded yet.")
    else:
        for wd in wd_rows:
            pdf.kv_line(
                f"Tick #{wd.id}",
                f"{wd.model_name or '-'} | Health={wd.health_status} | Samples={wd.samples_checked} | Action={wd.action_taken}",
            )

    # 9. Alerts & Corrective Actions
    pdf.section_title("9. Alerts & Corrective Actions")
    al_stmt = select(Alert).order_by(Alert.created_at.desc())
    if model_id is not None:
        al_stmt = al_stmt.where(Alert.model_id == model_id)
    alerts = list(db.scalars(al_stmt.limit(20)))
    if not alerts:
        pdf.kv_line("Alerts", "No operational alerts raised.")
    else:
        for al in alerts:
            pdf.kv_line(
                f"Alert #{al.id} [{al.severity}]",
                f"{al.alert_type} ({al.resolution_status}) | {al.title} - {al.message}",
            )

    return bytes(pdf.output())
