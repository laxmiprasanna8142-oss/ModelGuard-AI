import json
from pathlib import Path
from typing import Any
from uuid import uuid4

from evidently import Report
from evidently.presets import DataDriftPreset
from fastapi import HTTPException, status
import numpy as np
import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.lifecycle import ModelLifecycleStatus
from app.db.models import DriftReport, MonitoringRecord, PredictionRecord, WatchdogSettings
from app.services.dataset_service import get_dataset_detail, load_reference_dataframe
from app.services.deployment_service import get_active_deployment, get_loaded_bundle
from app.services.evaluation_service import evaluate_predictions
from app.services.registry_service import get_model_version
from app.services.unexpected_data_service import (
    compute_statistical_drift_tests,
    record_unexpected_event,
)
from app.utils.psi import (
    compute_categorical_psi,
    compute_dataframe_psi,
    compute_numeric_psi,
)


def _extract_evidently_summary(snap_dict: dict[str, Any]) -> tuple[int, int, float, dict[str, Any]]:
    """Parse Evidently 0.7.x DataDriftPreset snapshot dict safely."""
    metrics = snap_dict.get("metrics", [])
    drifted_count = 0
    drift_share = 0.0
    column_scores: dict[str, float] = {}
    column_drifted: dict[str, bool] = {}

    for metric in metrics:
        cfg = metric.get("config", {})
        mtype = cfg.get("type", "")
        value = metric.get("value")

        if "DriftedColumnsCount" in mtype and isinstance(value, dict):
            drifted_count = int(value.get("count", 0))
            drift_share = round(float(value.get("share", 0.0)), 6)
        elif "ValueDrift" in mtype and "column" in cfg:
            col = str(cfg["column"])
            method = str(cfg.get("method", "")).lower()
            threshold = float(cfg.get("threshold", 0.05))
            try:
                score = round(float(value), 6)
                column_scores[col] = score
                column_drifted[col] = (
                    score < threshold if "p_value" in method else score >= threshold
                )
            except (TypeError, ValueError):
                pass

    total_cols = len(column_scores)
    return drifted_count, total_cols, drift_share, {
        "column_drift_scores": column_scores,
        "column_drifted": column_drifted,
        "drifted_columns_count": drifted_count,
        "drift_share": drift_share,
    }


def _compute_missing_value_changes(
    ref_df: pd.DataFrame,
    cur_df: pd.DataFrame,
    columns: list[str],
) -> dict[str, Any]:
    """Compare per-feature and overall missing rates between reference and incoming windows."""
    per_feature: dict[str, dict[str, float]] = {}
    for col in columns:
        ref_rate = float(ref_df[col].isna().mean()) if len(ref_df) > 0 else 0.0
        cur_rate = float(cur_df[col].isna().mean()) if len(cur_df) > 0 else 0.0
        per_feature[col] = {
            "reference_missing_pct": round(ref_rate * 100.0, 2),
            "current_missing_pct": round(cur_rate * 100.0, 2),
            "delta_pct": round((cur_rate - ref_rate) * 100.0, 2),
        }

    overall_ref = float(ref_df[columns].isna().mean().mean()) if columns and len(ref_df) > 0 else 0.0
    overall_cur = float(cur_df[columns].isna().mean().mean()) if columns and len(cur_df) > 0 else 0.0
    return {
        "reference_overall_missing_pct": round(overall_ref * 100.0, 2),
        "current_overall_missing_pct": round(overall_cur * 100.0, 2),
        "overall_delta_pct": round((overall_cur - overall_ref) * 100.0, 2),
        "per_feature": per_feature,
    }


def _compute_feature_distributions(
    ref_df: pd.DataFrame,
    cur_df: pd.DataFrame,
    columns: list[str],
) -> dict[str, dict[str, Any]]:
    """Build aligned distribution bins/categories comparing Reference vs Incoming Data."""
    distributions: dict[str, dict[str, Any]] = {}
    for col in columns:
        if pd.api.types.is_numeric_dtype(ref_df[col]):
            ref_vals = pd.to_numeric(ref_df[col], errors="coerce").dropna()
            cur_vals = pd.to_numeric(cur_df[col], errors="coerce").dropna()
            if len(ref_vals) == 0:
                continue
            combined = pd.concat([ref_vals, cur_vals], ignore_index=True)
            _, bin_edges = np.histogram(combined, bins=8)
            ref_counts, _ = np.histogram(ref_vals, bins=bin_edges)
            cur_counts, _ = np.histogram(cur_vals, bins=bin_edges)
            labels = [
                f"{bin_edges[i]:.2f}–{bin_edges[i + 1]:.2f}"
                for i in range(len(bin_edges) - 1)
            ]
            distributions[col] = {
                "type": "numeric",
                "labels": labels,
                "reference_pct": [
                    round(float(c / max(ref_counts.sum(), 1) * 100.0), 2)
                    for c in ref_counts
                ],
                "current_pct": [
                    round(float(c / max(cur_counts.sum(), 1) * 100.0), 2)
                    for c in cur_counts
                ],
            }
        else:
            ref_cat = ref_df[col].fillna("__MISSING__").astype(str)
            cur_cat = cur_df[col].fillna("__MISSING__").astype(str)
            cats = sorted(set(ref_cat.unique()).union(set(cur_cat.unique())))[:12]
            ref_freq = ref_cat.value_counts(normalize=True)
            cur_freq = cur_cat.value_counts(normalize=True)
            distributions[col] = {
                "type": "categorical",
                "labels": cats,
                "reference_pct": [round(float(ref_freq.get(c, 0.0) * 100.0), 2) for c in cats],
                "current_pct": [round(float(cur_freq.get(c, 0.0) * 100.0), 2) for c in cats],
            }
    return distributions


def _compute_prediction_drift(
    pipeline: Any,
    ref_features: pd.DataFrame,
    preds: list[PredictionRecord],
    task_type: str,
    psi_warn: float,
) -> dict[str, Any]:
    """Compare model predictions on Reference baseline vs Incoming production predictions."""
    try:
        ref_preds = pd.Series(pipeline.predict(ref_features))
    except Exception:
        return {"available": False, "prediction_psi": 0.0, "drift_detected": False}

    cur_preds = pd.Series([p.predicted_value for p in preds])
    if task_type == "classification":
        ref_str = ref_preds.astype(str)
        cur_str = cur_preds.astype(str)
        pred_psi = compute_categorical_psi(ref_str, cur_str)
        labels = sorted(set(ref_str.unique()).union(set(cur_str.unique())))
        ref_freq = ref_str.value_counts(normalize=True)
        cur_freq = cur_str.value_counts(normalize=True)
        dist = {
            "labels": [f"Class {l}" for l in labels],
            "reference_pct": [round(float(ref_freq.get(l, 0.0) * 100.0), 2) for l in labels],
            "current_pct": [round(float(cur_freq.get(l, 0.0) * 100.0), 2) for l in labels],
        }
    else:
        ref_num = pd.to_numeric(ref_preds, errors="coerce").dropna()
        cur_num = pd.to_numeric(cur_preds, errors="coerce").dropna()
        pred_psi = compute_numeric_psi(ref_num, cur_num)
        combined = pd.concat([ref_num, cur_num], ignore_index=True)
        _, edges = np.histogram(combined, bins=8)
        rc, _ = np.histogram(ref_num, bins=edges)
        cc, _ = np.histogram(cur_num, bins=edges)
        dist = {
            "labels": [f"{edges[i]:.1f}–{edges[i + 1]:.1f}" for i in range(len(edges) - 1)],
            "reference_pct": [round(float(c / max(rc.sum(), 1) * 100.0), 2) for c in rc],
            "current_pct": [round(float(c / max(cc.sum(), 1) * 100.0), 2) for c in cc],
        }

    return {
        "available": True,
        "prediction_psi": round(float(pred_psi), 6),
        "drift_detected": bool(pred_psi >= psi_warn),
        "distribution": dist,
    }


def _evaluate_window_performance(
    preds: list[PredictionRecord],
    version: Any,
    drop_threshold: float,
) -> dict[str, Any]:
    """Evaluate live performance strictly on labeled outcomes; never invent when labels absent."""
    labeled = [p for p in preds if p.is_labeled]
    if len(labeled) < 5:
        return {
            "status": "UNAVAILABLE_NO_LABELS",
            "labeled_count": len(labeled),
            "baseline_metric_name": version.primary_metric_name,
            "baseline_metric_value": version.primary_metric_value,
            "live_metric_value": None,
            "live_metrics": None,
            "performance_degraded": False,
            "message": (
                f"Performance unavailable: only {len(labeled)} labeled sample(s) "
                "(minimum 5 required). Drift alone does not imply performance drop."
            ),
        }

    y_true = [p.actual_value for p in labeled]
    y_pred = [p.predicted_value for p in labeled]
    live_metrics, primary_name, live_primary_val = evaluate_predictions(
        y_true=y_true,
        y_pred=y_pred,
        task_type=version.task_type,
    )
    baseline_val = version.primary_metric_value
    higher_is_better = primary_name not in ("rmse", "mae", "mse")
    if baseline_val is None:
        delta = None
        degraded = False
        perf_status = "AVAILABLE_NO_BASELINE"
        perf_msg = f"Live {primary_name}={live_primary_val:.4f} computed; no baseline metric provided on import."
    else:
        delta = (
            round(live_primary_val - baseline_val, 6)
            if higher_is_better
            else round(baseline_val - live_primary_val, 6)
        )
        degraded = (
            (baseline_val - live_primary_val) >= drop_threshold
            if higher_is_better
            else (live_primary_val - baseline_val) >= drop_threshold
        )
        perf_status = "AVAILABLE"
        perf_msg = (
            "Performance degradation detected." if degraded else "Live performance within baseline threshold."
        )

    return {
        "status": perf_status,
        "labeled_count": len(labeled),
        "baseline_metric_name": primary_name,
        "baseline_metric_value": baseline_val,
        "live_metric_value": live_primary_val,
        "metric_delta": delta,
        "live_metrics": live_metrics,
        "baseline_metrics": version.metrics,
        "performance_degraded": bool(degraded),
        "message": perf_msg,
    }


def run_drift_analysis(
    db: Session,
    model_version_id: int | None = None,
    window_size: int = 200,
    psi_warning_threshold: float | None = None,
    psi_critical_threshold: float | None = None,
    drift_share_threshold: float | None = None,
) -> DriftReport:
    """Compare training reference baseline against incoming prediction inputs using Evidently + PSI."""
    if model_version_id is None:
        dep = get_active_deployment(db)
        model_version_id = dep.model_version_id

    version = get_model_version(db, model_version_id)
    dataset = get_dataset_detail(db, version.dataset_id) if version.dataset_id is not None else None
    bundle = get_loaded_bundle(version)

    preds = list(
        db.scalars(
            select(PredictionRecord)
            .where(PredictionRecord.model_version_id == version.id)
            .order_by(PredictionRecord.created_at.desc())
            .limit(window_size)
        )
    )
    if len(preds) < 5:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="At least 5 logged prediction records are required to compute drift.",
        )

    if dataset is not None:
        ref_df = load_reference_dataframe(dataset)
        target_col = dataset.target_column
        ref_name = dataset.name
    elif len(preds) >= 20:
        # Imported model without attached CSV baseline: compare against earliest historical prediction baseline
        older_preds = list(
            db.scalars(
                select(PredictionRecord)
                .where(PredictionRecord.model_version_id == version.id)
                .order_by(PredictionRecord.created_at.asc())
                .limit(min(200, max(10, len(preds) // 2)))
            )
        )
        ref_df = pd.DataFrame([p.input_features for p in older_preds])
        target_col = version.target_column
        ref_name = f"{version.version_tag} Baseline Window ({len(ref_df)} rows)"
    else:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                "No reference dataset is linked to this imported model yet. "
                "Attach a dataset during import or log at least 20 baseline predictions before running statistical drift comparison."
            ),
        )

    feature_cols = list(bundle.get("feature_columns") or [c for c in ref_df.columns if c != target_col])
    cur_features = pd.DataFrame([p.input_features for p in preds])

    missing_features = [c for c in feature_cols if c not in cur_features.columns]
    unexpected_features = [c for c in cur_features.columns if c not in feature_cols]
    dtype_mismatches: list[str] = []
    common_cols = [c for c in feature_cols if c in ref_df.columns and c in cur_features.columns]
    ref_aligned = ref_df[common_cols].copy()
    cur_aligned = cur_features[common_cols].copy()
    for col in common_cols:
        if pd.api.types.is_numeric_dtype(ref_aligned[col]):
            raw_cur = cur_aligned[col]
            coerced = pd.to_numeric(raw_cur, errors="coerce")
            if coerced.isna().sum() > raw_cur.isna().sum():
                dtype_mismatches.append(col)
            cur_aligned[col] = coerced
    schema_changes = {
        "schema_changed": bool(missing_features or unexpected_features or dtype_mismatches),
        "missing_features": missing_features,
        "unexpected_features": unexpected_features,
        "dtype_mismatches": dtype_mismatches,
    }

    psi_scores = compute_dataframe_psi(ref_aligned, cur_aligned, common_cols)
    max_psi = max(psi_scores.values()) if psi_scores else 0.0
    stat_tests = compute_statistical_drift_tests(ref_aligned, cur_aligned, common_cols)

    report = Report([DataDriftPreset()])
    snapshot = report.run(reference_data=ref_aligned, current_data=cur_aligned)
    snap_dict = json.loads(snapshot.json())
    drifted_count, total_cols, ev_drift_share, ev_summary = _extract_evidently_summary(snap_dict)
    total_cols = total_cols or len(common_cols)

    psi_warn = psi_warning_threshold or settings.drift_psi_warning_threshold
    psi_crit = psi_critical_threshold or settings.drift_psi_critical_threshold
    share_thresh = drift_share_threshold or settings.drift_share_trigger_threshold

    ev_drifted_map = ev_summary.get("column_drifted", {})
    affected_features = sorted(
        {
            col
            for col in common_cols
            if psi_scores.get(col, 0.0) >= psi_crit
            or bool(ev_drifted_map.get(col, False))
            or bool(stat_tests.get(col, {}).get("drifted", False))
        }
    )
    effective_share = max(
        ev_drift_share,
        round(len(affected_features) / max(len(common_cols), 1), 6),
    )
    drift_detected = bool(
        max_psi >= psi_crit
        or effective_share >= share_thresh
        or (drifted_count > 0 and ev_drift_share >= share_thresh)
    )

    missing_changes = _compute_missing_value_changes(ref_aligned, cur_aligned, common_cols)
    feature_distributions = _compute_feature_distributions(ref_aligned, cur_aligned, common_cols)
    prediction_drift = _compute_prediction_drift(
        pipeline=bundle["pipeline"],
        ref_features=ref_aligned,
        preds=preds,
        task_type=version.task_type,
        psi_warn=psi_warn,
    )
    perf_summary = _evaluate_window_performance(
        preds=preds,
        version=version,
        drop_threshold=settings.performance_drop_threshold,
    )

    cfg = db.get(WatchdogSettings, 1)
    low_conf_thresh = float(cfg.low_confidence_threshold) if cfg else 0.60
    ood_rate_thresh = float(cfg.ood_rate_warning_threshold) if cfg else 0.15
    ood_count = sum(1 for p in preds if getattr(p, "is_ood", False))
    ood_rate = round(ood_count / max(len(preds), 1), 4)

    confs = [float(p.prediction_confidence) for p in preds if p.prediction_confidence is not None]
    if version.task_type == "classification" and confs:
        low_conf_count = sum(1 for c in confs if c < low_conf_thresh)
        confidence_summary = {
            "available": True,
            "avg_confidence": round(float(np.mean(confs)), 4),
            "min_confidence": round(float(np.min(confs)), 4),
            "low_confidence_count": low_conf_count,
            "low_confidence_threshold": low_conf_thresh,
            "calibration_note": "Raw predicted class probabilities may be uncalibrated; low confidence alone does not prove model error.",
        }
    else:
        low_conf_count = 0
        confidence_summary = {
            "available": False,
            "avg_confidence": None,
            "min_confidence": None,
            "low_confidence_count": 0,
            "low_confidence_threshold": low_conf_thresh,
            "calibration_note": (
                "Regression model: confidence probabilities not applicable and not fabricated."
                if version.task_type == "regression"
                else "Probability confidence unavailable."
            ),
        }

    ood_summary = {
        "ood_count": ood_count,
        "window_size": len(preds),
        "ood_rate": ood_rate,
        "ood_rate_warning_threshold": ood_rate_thresh,
        "ood_flagged": bool(ood_count > 0 and ood_rate >= ood_rate_thresh),
    }

    detection_statuses: list[str] = []
    if schema_changes["schema_changed"]:
        detection_statuses.append("Schema Invalid")
    if drift_detected:
        detection_statuses.append("Data Drift Detected")
    if ood_count > 0:
        detection_statuses.append("Out-of-Distribution")
    if low_conf_count > 0:
        detection_statuses.append("Low Prediction Confidence")
    if (drift_detected or ood_count > 0) and perf_summary["status"] == "UNAVAILABLE_NO_LABELS":
        detection_statuses.append("Awaiting Actual Labels")
    if not detection_statuses and max_psi >= psi_warn:
        detection_statuses.append("Warning")
    primary_detection_status = detection_statuses[0] if detection_statuses else "Normal"

    dataset_comparison = {
        "reference_dataset_name": ref_name,
        "reference_row_count": int(len(ref_aligned)),
        "current_window_count": int(len(cur_aligned)),
        "labeled_outcome_count": perf_summary["labeled_count"],
        "numeric_features": list(bundle.get("numeric_columns", [])),
        "categorical_features": list(bundle.get("categorical_columns", [])),
        "schema_changes": schema_changes,
        "statistical_tests": stat_tests,
    }
    ev_summary["schema_changes"] = schema_changes
    ev_summary["statistical_tests"] = stat_tests
    ev_summary["ood_summary"] = ood_summary
    ev_summary["confidence_summary"] = confidence_summary
    ev_summary["detection_statuses"] = detection_statuses or ["Normal"]
    ev_summary["primary_detection_status"] = primary_detection_status

    reports_dir = Path(settings.storage_dir) / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    report_file = reports_dir / f"drift_v{version.id}_{uuid4().hex[:8]}.json"
    report_payload = {
        "model_version_id": version.id,
        "version_tag": version.version_tag,
        "dataset_comparison": dataset_comparison,
        "drift_detected": drift_detected,
        "drift_share": effective_share,
        "max_psi": round(float(max_psi), 6),
        "affected_features": affected_features,
        "feature_psi": psi_scores,
        "missing_value_changes": missing_changes,
        "prediction_drift": prediction_drift,
        "evidently": ev_summary,
        "performance_summary": perf_summary,
    }
    report_file.write_text(json.dumps(report_payload, indent=2), encoding="utf-8")

    mon_record = MonitoringRecord(
        model_version_id=version.id,
        window_size=len(preds),
        labeled_count=perf_summary["labeled_count"],
        drift_detected=drift_detected,
        drift_share=effective_share,
        max_psi=round(float(max_psi), 6),
        live_metrics=perf_summary["live_metrics"],
        performance_status=perf_summary["status"],
        performance_degraded=perf_summary["performance_degraded"],
        baseline_metric_value=perf_summary["baseline_metric_value"],
        live_metric_value=perf_summary["live_metric_value"],
    )
    db.add(mon_record)
    db.flush()

    drift_report = DriftReport(
        model_version_id=version.id,
        monitoring_record_id=mon_record.id,
        dataset_drift_detected=drift_detected,
        drifted_columns_count=max(drifted_count, len(affected_features)),
        total_columns_count=total_cols,
        drift_share=effective_share,
        max_psi=round(float(max_psi), 6),
        affected_features=affected_features,
        feature_psi=psi_scores,
        evidently_summary=ev_summary,
        dataset_comparison=dataset_comparison,
        missing_value_changes=missing_changes,
        feature_distributions=feature_distributions,
        prediction_drift=prediction_drift,
        performance_summary=perf_summary,
        report_path=str(report_file),
    )
    db.add(drift_report)
    db.flush()

    if schema_changes["schema_changed"]:
        record_unexpected_event(
            db=db,
            version=version,
            event_status="Schema Invalid",
            severity="WARNING",
            check_source="schema_validation",
            affected_features=schema_changes["missing_features"] + schema_changes["unexpected_features"] + schema_changes["dtype_mismatches"],
            explanation=f"Schema anomalies detected in monitoring window: {schema_changes}",
            details=schema_changes,
            drift_report_id=drift_report.id,
        )
    if drift_detected:
        record_unexpected_event(
            db=db,
            version=version,
            event_status="Data Drift Detected",
            severity="CRITICAL",
            check_source="drift_detection",
            affected_features=affected_features,
            explanation=(
                f"Statistical drift (PSI/Evidently/KS/Chi2) exceeded threshold (max PSI={max_psi:.3f}, "
                f"share={effective_share:.2f}) across {affected_features}."
            ),
            details={"max_psi": round(float(max_psi), 4), "drift_share": effective_share},
            drift_report_id=drift_report.id,
        )
        if perf_summary["status"] == "UNAVAILABLE_NO_LABELS":
            record_unexpected_event(
                db=db,
                version=version,
                event_status="Awaiting Actual Labels",
                severity="INFO",
                check_source="drift_detection",
                affected_features=affected_features,
                explanation="Drift detected without sufficient ground-truth outcomes; performance impact cannot be verified until actual labels arrive.",
                details={"labeled_count": perf_summary["labeled_count"]},
                drift_report_id=drift_report.id,
            )
    elif ood_summary["ood_flagged"]:
        record_unexpected_event(
            db=db,
            version=version,
            event_status="Out-of-Distribution",
            severity="WARNING",
            check_source="isolation_forest_ood",
            affected_features=affected_features,
            explanation=f"IsolationForest flagged {ood_count}/{len(preds)} ({ood_rate * 100:.1f}%) incoming records as out-of-distribution.",
            details=ood_summary,
            drift_report_id=drift_report.id,
        )

    if drift_detected:
        version.status = ModelLifecycleStatus.DRIFT_DETECTED.value
    elif version.status in (
        ModelLifecycleStatus.DEPLOYED.value,
        ModelLifecycleStatus.DRIFT_DETECTED.value,
    ):
        version.status = ModelLifecycleStatus.MONITORING.value

    db.commit()
    db.refresh(drift_report)
    return drift_report


def list_drift_reports(
    db: Session,
    model_version_id: int | None = None,
    limit: int = 50,
) -> list[DriftReport]:
    """List persisted DriftReports newest first."""
    stmt = select(DriftReport).order_by(DriftReport.created_at.desc()).limit(limit)
    if model_version_id is not None:
        stmt = stmt.where(DriftReport.model_version_id == model_version_id)
    return list(db.scalars(stmt))


def get_drift_report(db: Session, report_id: int) -> DriftReport:
    """Fetch a single DriftReport by ID or raise 404."""
    report = db.get(DriftReport, report_id)
    if not report:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Drift report {report_id} not found.",
        )
    return report
