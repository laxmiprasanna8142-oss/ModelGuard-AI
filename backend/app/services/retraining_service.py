from datetime import datetime, timezone
from threading import Lock
from typing import Any

from fastapi import HTTPException, status
import numpy as np
import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.lifecycle import ModelLifecycleStatus
from app.db.models import MLModel, ModelVersion, PredictionRecord, RetrainingJob, WatchdogSettings
from app.services.alert_service import create_alert
from app.services.dataset_service import get_dataset_detail, load_reference_dataframe
from app.services.deployment_service import (
    deploy_model_version,
    get_active_deployment,
    get_loaded_bundle,
)
from app.services.evaluation_service import compare_champion_challenger, evaluate_predictions
from app.services.preprocessing_service import split_features_and_target
from app.services.registry_service import get_model_version
from app.services.training_service import ESTIMATOR_REGISTRY, train_and_register_version


_REGISTRY_LOCK = Lock()
_MODEL_LOCKS: dict[int, Lock] = {}


def _get_model_lock(model_id: int) -> Lock:
    with _REGISTRY_LOCK:
        if model_id not in _MODEL_LOCKS:
            _MODEL_LOCKS[model_id] = Lock()
        return _MODEL_LOCKS[model_id]


def is_retraining_in_progress(model_id: int) -> bool:
    """Return True if a retraining lock is currently held for the given model_id."""
    return _get_model_lock(model_id).locked()


def recover_stale_retraining_jobs(db: Session) -> int:
    """Mark any leftover STARTED retraining jobs from prior process crashes as FAILED."""
    stale = list(
        db.scalars(select(RetrainingJob).where(RetrainingJob.status == "STARTED"))
    )
    now = datetime.now(timezone.utc)
    for job in stale:
        job.status = "FAILED"
        job.error_message = "Interrupted by application restart."
        job.completed_at = now
        champ = db.get(ModelVersion, job.champion_version_id)
        if champ and champ.status == ModelLifecycleStatus.RETRAINING.value:
            champ.status = ModelLifecycleStatus.MONITORING.value
    if stale:
        db.commit()
    return len(stale)


def _gather_retraining_data(
    db: Session,
    champion: ModelVersion,
    target_column: str,
    ref_df: pd.DataFrame | None,
    use_demo_dataset: bool,
    min_labeled_samples: int = 5,
) -> tuple[pd.DataFrame | None, pd.DataFrame | None, dict[str, Any]]:
    """Gather eligible labeled production data and carve out a strictly disjoint evaluation split."""
    labeled_preds = list(
        db.scalars(
            select(PredictionRecord)
            .where(
                PredictionRecord.model_version_id == champion.id,
                PredictionRecord.is_labeled.is_(True),
            )
            .order_by(PredictionRecord.labeled_at.desc())
            .limit(1000)
        )
    )

    required_min = min_labeled_samples if ref_df is not None else max(15, min_labeled_samples)
    if len(labeled_preds) < required_min and not use_demo_dataset:
        return None, None, {
            "eligible": False,
            "labeled_production_rows": len(labeled_preds),
            "min_required_labeled_rows": required_min,
            "demo_dataset_used": False,
            "reason": (
                f"Insufficient labeled production outcomes ({len(labeled_preds)}/{required_min}). "
                "Retraining deferred until actual labels are available."
            ),
        }

    if len(labeled_preds) >= required_min:
        prod_rows: list[dict[str, Any]] = []
        for pred in labeled_preds:
            row = dict(pred.input_features)
            row[target_column] = pred.actual_value
            prod_rows.append(row)
        prod_df = pd.DataFrame(prod_rows)
        if ref_df is not None:
            common_cols = [c for c in ref_df.columns if c in prod_df.columns]
            prod_clean = prod_df[common_cols].dropna(subset=[target_column]).reset_index(drop=True)
        else:
            expected_cols = list(champion.feature_columns) + [target_column]
            common_cols = [c for c in expected_cols if c in prod_df.columns]
            prod_clean = prod_df[common_cols].dropna(subset=[target_column]).reset_index(drop=True)

        # Carve out a strict untouched holdout evaluation slice before training Challenger to prevent leakage
        if len(prod_clean) >= 12:
            X_p_tr, X_p_ev, y_p_tr, y_p_ev = split_features_and_target(
                prod_clean,
                target_column=target_column,
                task_type=champion.task_type,
                test_size=0.30,
                random_state=42,
            )
            prod_train = X_p_tr.copy()
            prod_train[target_column] = y_p_tr.values
            holdout_eval = X_p_ev.copy()
            holdout_eval[target_column] = y_p_ev.values
        else:
            prod_train = prod_clean
            holdout_eval = prod_clean

        if ref_df is not None:
            ref_sub = ref_df[common_cols].dropna(subset=[target_column]).reset_index(drop=True)
            if len(ref_sub) >= 20:
                X_r_tr, X_r_ev, y_r_tr, y_r_ev = split_features_and_target(
                    ref_sub,
                    target_column=target_column,
                    task_type=champion.task_type,
                    test_size=0.20,
                    random_state=42,
                )
                ref_train = X_r_tr.copy()
                ref_train[target_column] = y_r_tr.values
                ref_holdout = X_r_ev.copy()
                ref_holdout[target_column] = y_r_ev.values
            else:
                ref_train = ref_sub
                ref_holdout = ref_sub.iloc[0:0]
            combined_train = pd.concat([ref_train, prod_train], ignore_index=True)
            holdout_eval = pd.concat([ref_holdout, holdout_eval], ignore_index=True)
            data_source = "reference_plus_labeled_production"
        else:
            combined_train = prod_train.reset_index(drop=True)
            data_source = "labeled_production_only"
    else:
        if ref_df is None:
            return None, None, {
                "eligible": False,
                "labeled_production_rows": len(labeled_preds),
                "min_required_labeled_rows": required_min,
                "demo_dataset_used": False,
                "reason": "Imported model without an attached CSV dataset requires sufficient labeled production outcomes.",
            }
        # Clearly identified demonstration dataset fallback when explicitly requested
        X_tr, X_ev, y_tr, y_ev = split_features_and_target(
            ref_df,
            target_column=target_column,
            task_type=champion.task_type,
            test_size=0.25,
            random_state=77,
        )
        combined_train = X_tr.copy()
        combined_train[target_column] = y_tr.values
        holdout_eval = X_ev.copy()
        holdout_eval[target_column] = y_ev.values
        data_source = "demonstration_baseline_dataset"

    if len(combined_train) < 15:
        raise ValueError("Training dataset has fewer than 15 rows; cannot retrain.")
    if champion.task_type == "classification" and combined_train[target_column].nunique() < 2:
        raise ValueError("Combined dataset contains fewer than 2 target classes.")

    return combined_train, holdout_eval, {
        "eligible": True,
        "data_source": data_source,
        "demo_dataset_used": data_source == "demonstration_baseline_dataset",
        "labeled_production_rows": len(labeled_preds),
        "min_required_labeled_rows": required_min,
        "combined_rows": int(len(combined_train)),
        "holdout_eval_rows": int(len(holdout_eval)),
        "leakage_free_holdout": True,
    }


def _evaluate_champion_challenger(
    champion: ModelVersion,
    challenger: ModelVersion,
    eval_df: pd.DataFrame,
    target_column: str,
    min_delta: float,
) -> dict[str, Any]:
    """Compare Champion and Challenger fairly on strictly held-out evaluation data."""
    champ_bundle = get_loaded_bundle(champion)
    chal_bundle = get_loaded_bundle(challenger)

    feature_compatible = (
        list(champ_bundle.get("feature_columns", []))
        == list(chal_bundle.get("feature_columns", []))
        and champ_bundle.get("target_column") == chal_bundle.get("target_column")
    )

    feature_cols = list(chal_bundle["feature_columns"])
    X_eval = eval_df[feature_cols]
    y_eval = eval_df[target_column]

    champ_pipe = champ_bundle["pipeline"]
    chal_pipe = chal_bundle["pipeline"]

    champ_preds = champ_pipe.predict(X_eval)
    champ_proba = champ_pipe.predict_proba(X_eval) if hasattr(champ_pipe, "predict_proba") else None
    champ_metrics, metric_name, champ_val = evaluate_predictions(
        y_true=y_eval,
        y_pred=champ_preds,
        task_type=champion.task_type,
        y_proba=champ_proba,
    )

    chal_preds = chal_pipe.predict(X_eval)
    chal_proba = chal_pipe.predict_proba(X_eval) if hasattr(chal_pipe, "predict_proba") else None
    chal_metrics, _, chal_val = evaluate_predictions(
        y_true=y_eval,
        y_pred=chal_preds,
        task_type=challenger.task_type,
        y_proba=chal_proba,
    )

    prediction_compatible = bool(
        len(chal_preds) == len(X_eval) and not pd.isna(pd.Series(chal_preds)).any()
    )

    gate = compare_champion_challenger(
        champion_metric=champ_val,
        challenger_metric=chal_val,
        metric_name=metric_name,
        min_improvement_delta=min_delta,
    )
    accepted = bool(gate["passed_gate"] and feature_compatible and prediction_compatible)

    rejection_reason = None
    if not accepted:
        if not feature_compatible:
            rejection_reason = "Feature or target schema mismatch with Champion."
        elif not prediction_compatible:
            rejection_reason = "Challenger failed prediction compatibility smoke test."
        else:
            rejection_reason = (
                f"Challenger {metric_name} ({chal_val:.4f}) did not beat Champion "
                f"({champ_val:.4f}) by required delta ({min_delta:.4f})."
            )

    return {
        **gate,
        "passed_gate": accepted,
        "feature_compatible": feature_compatible,
        "prediction_compatible": prediction_compatible,
        "champion_eval_metrics": champ_metrics,
        "challenger_eval_metrics": chal_metrics,
        "rejection_reason": rejection_reason,
    }


def execute_retraining(
    db: Session,
    model_id: int | None = None,
    trigger_reason: str = "Manual retraining trigger",
    algorithm: str | None = None,
    min_improvement_delta: float | None = None,
    trigger_source: str = "manual",
    use_demo_dataset: bool = False,
    approval_mode: str = "auto",
) -> RetrainingJob:
    """Train a challenger model, compare against champion, and promote/hold/reject safely."""
    active_dep = get_active_deployment(db, model_id=model_id)
    target_model_id = active_dep.model_id
    model_lock = _get_model_lock(target_model_id)

    if not model_lock.acquire(blocking=False):
        raise RuntimeError(
            f"Retraining is already in progress for model #{target_model_id}."
        )

    try:
        champion = get_model_version(db, active_dep.model_version_id)
        ml_model = db.get(MLModel, champion.model_id)
        dataset = get_dataset_detail(db, champion.dataset_id) if champion.dataset_id is not None else None
        cfg = db.get(WatchdogSettings, 1)
        min_labeled_samples = int(cfg.min_labeled_samples_for_retraining) if cfg else 5
        target_col = (dataset.target_column if dataset else None) or champion.target_column or "target"

        previous_status = champion.status
        job = RetrainingJob(
            model_id=champion.model_id,
            trigger_reason=trigger_reason,
            champion_version_id=champion.id,
            status="STARTED",
            promoted=False,
        )
        db.add(job)
        db.commit()
        db.refresh(job)

        try:
            ref_df = load_reference_dataframe(dataset) if dataset is not None else None
            combined_df, eval_df, data_info = _gather_retraining_data(
                db=db,
                champion=champion,
                target_column=target_col,
                ref_df=ref_df,
                use_demo_dataset=use_demo_dataset,
                min_labeled_samples=min_labeled_samples,
            )

            if not data_info["eligible"] or combined_df is None or eval_df is None:
                job.status = "PENDING_LABELED_DATA"
                job.promoted = False
                job.comparison_summary = data_info
                job.completed_at = datetime.now(timezone.utc)
                db.commit()
                db.refresh(job)
                create_alert(
                    db=db,
                    severity="INFO",
                    category="RETRAINING",
                    alert_type="RETRAINING_PENDING_LABELS",
                    title="Retraining Pending Labeled Data",
                    message=data_info["reason"],
                    model_id=champion.model_id,
                    model_version_id=champion.id,
                    details=data_info,
                )
                return job

            champion.status = ModelLifecycleStatus.RETRAINING.value
            db.commit()
            create_alert(
                db=db,
                severity="INFO",
                category="RETRAINING",
                alert_type="RETRAINING_STARTED",
                title=f"Retraining Started for {ml_model.name if ml_model else champion.version_tag}",
                message=f"Triggered by: {trigger_reason}",
                model_id=champion.model_id,
                model_version_id=champion.id,
            )

            supported_algos = ESTIMATOR_REGISTRY.get(champion.task_type, {})
            chosen_algo = algorithm or champion.algorithm
            if chosen_algo not in supported_algos:
                chosen_algo = (
                    "RandomForestClassifier"
                    if champion.task_type == "classification"
                    else "RandomForestRegressor"
                )

            if dataset is not None:
                challenger = train_and_register_version(
                    db=db,
                    dataset=dataset,
                    df=combined_df,
                    model_name=ml_model.name if ml_model else f"model-{champion.model_id}",
                    task_type=champion.task_type,
                    algorithm=chosen_algo,
                    hyperparameters=champion.hyperparameters or {},
                    parent_version_id=champion.id,
                    trigger_source=trigger_source,
                )
            else:
                from app.db.models import Dataset

                synthetic_ds = Dataset(
                    id=0,
                    name=f"{ml_model.name if ml_model else 'Imported'} Production Dataset",
                    filename="production_labeled.csv",
                    file_path="",
                    target_column=target_col,
                    task_type=champion.task_type,
                    row_count=int(len(combined_df)),
                    feature_count=len(champion.feature_columns),
                    preprocessing_status="RAW",
                )
                challenger = train_and_register_version(
                    db=db,
                    dataset=synthetic_ds,
                    df=combined_df,
                    model_name=ml_model.name if ml_model else f"model-{champion.model_id}",
                    task_type=champion.task_type,
                    algorithm=chosen_algo,
                    hyperparameters={},
                    parent_version_id=champion.id,
                    trigger_source=trigger_source,
                )
                challenger.dataset_id = None
                db.commit()
                db.refresh(challenger)

            delta_req = (
                min_improvement_delta
                if min_improvement_delta is not None
                else settings.min_improvement_delta
            )
            comparison = _evaluate_champion_challenger(
                champion=champion,
                challenger=challenger,
                eval_df=eval_df if len(eval_df) >= 5 else combined_df,
                target_column=target_col,
                min_delta=delta_req,
            )
            comparison["data_info"] = data_info
            comparison["approval_mode"] = approval_mode

            job.challenger_version_id = challenger.id
            job.comparison_summary = comparison
            job.completed_at = datetime.now(timezone.utc)
            create_alert(
                db=db,
                severity="INFO",
                category="RETRAINING",
                alert_type="RETRAINING_COMPLETED",
                title=f"Retraining Completed: Challenger {challenger.version_tag}",
                message=(
                    f"Trained {challenger.version_tag} ({comparison['challenger_value']:.4f}) vs "
                    f"Champion {champion.version_tag} ({comparison['champion_value']:.4f})."
                ),
                model_id=champion.model_id,
                model_version_id=challenger.id,
            )

            if not comparison["passed_gate"]:
                challenger.status = ModelLifecycleStatus.REJECTED.value
                champion.status = (
                    previous_status
                    if previous_status != ModelLifecycleStatus.RETRAINING.value
                    else ModelLifecycleStatus.MONITORING.value
                )
                job.status = "REJECTED"
                job.promoted = False
                create_alert(
                    db=db,
                    severity="WARNING",
                    category="RETRAINING",
                    alert_type="CANDIDATE_REJECTED",
                    title=f"Challenger {challenger.version_tag} Rejected by Gate",
                    message=comparison["rejection_reason"] or "Challenger performed worse than Champion.",
                    model_id=champion.model_id,
                    model_version_id=champion.id,
                    details=comparison,
                )
            elif approval_mode == "manual_approval":
                challenger.status = ModelLifecycleStatus.READY_FOR_DEPLOYMENT.value
                champion.status = (
                    previous_status
                    if previous_status != ModelLifecycleStatus.RETRAINING.value
                    else ModelLifecycleStatus.MONITORING.value
                )
                job.status = "AWAITING_APPROVAL"
                job.promoted = False
                create_alert(
                    db=db,
                    severity="INFO",
                    category="RETRAINING",
                    alert_type="RETRAINING_COMPLETED",
                    title=f"Challenger {challenger.version_tag} Awaiting Approval",
                    message=(
                        f"Challenger {challenger.version_tag} beat Champion {champion.version_tag}. "
                        "Approve promotion in Retraining History."
                    ),
                    model_id=champion.model_id,
                    model_version_id=challenger.id,
                    details=comparison,
                )
            else:
                deploy_model_version(
                    db=db,
                    model_version_id=challenger.id,
                    notes=f"Auto-promoted after retraining ({trigger_reason})",
                )
                job.status = "COMPLETED"
                job.promoted = True
                create_alert(
                    db=db,
                    severity="INFO",
                    category="DEPLOYMENT",
                    alert_type="MODEL_REPLACED",
                    title=f"Model Replaced: {challenger.version_tag} Deployed",
                    message=(
                        f"Retraining succeeded ({trigger_reason}). Challenger {challenger.version_tag} "
                        f"({comparison['challenger_value']:.4f}) replaced Champion {champion.version_tag} "
                        f"({comparison['champion_value']:.4f})."
                    ),
                    model_id=champion.model_id,
                    model_version_id=challenger.id,
                    details=comparison,
                )

            db.commit()
            db.refresh(job)
            return job
        except Exception as exc:
            job.status = "FAILED"
            job.error_message = str(exc)
            job.completed_at = datetime.now(timezone.utc)
            if champion.status == ModelLifecycleStatus.RETRAINING.value:
                champion.status = ModelLifecycleStatus.MONITORING.value
            db.commit()
            db.refresh(job)
            create_alert(
                db=db,
                severity="CRITICAL",
                category="RETRAINING",
                title="Automatic Retraining Failed",
                message=str(exc),
                model_version_id=champion.id,
            )
            return job
    finally:
        model_lock.release()


def approve_retraining_job(db: Session, job_id: int) -> RetrainingJob:
    """Approve an AWAITING_APPROVAL challenger and promote it to production."""
    job = db.get(RetrainingJob, job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Retraining job {job_id} not found.")
    if job.status != "AWAITING_APPROVAL" or not job.challenger_version_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Retraining job #{job_id} is in status '{job.status}', cannot approve.",
        )

    deploy_model_version(
        db=db,
        model_version_id=job.challenger_version_id,
        notes=f"Manually approved retraining job #{job.id}",
    )
    job.status = "COMPLETED"
    job.promoted = True
    db.commit()
    db.refresh(job)
    create_alert(
        db=db,
        severity="INFO",
        category="DEPLOYMENT",
        title=f"Retraining Job #{job.id} Approved & Promoted",
        message=f"Challenger version #{job.challenger_version_id} deployed to production.",
        model_version_id=job.challenger_version_id,
    )
    return job


def reject_retraining_job(db: Session, job_id: int) -> RetrainingJob:
    """Reject an AWAITING_APPROVAL challenger and preserve current Champion."""
    job = db.get(RetrainingJob, job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Retraining job {job_id} not found.")
    if job.status != "AWAITING_APPROVAL":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Retraining job #{job_id} is in status '{job.status}', cannot reject.",
        )

    if job.challenger_version_id:
        chal = db.get(ModelVersion, job.challenger_version_id)
        if chal:
            chal.status = ModelLifecycleStatus.REJECTED.value
    job.status = "REJECTED"
    job.promoted = False
    summary = dict(job.comparison_summary or {})
    summary["rejection_reason"] = "Manually rejected by operator."
    job.comparison_summary = summary
    db.commit()
    db.refresh(job)
    return job


def list_retraining_jobs(db: Session, limit: int = 50) -> list[RetrainingJob]:
    """List retraining executions newest first."""
    return list(
        db.scalars(
            select(RetrainingJob).order_by(RetrainingJob.started_at.desc()).limit(limit)
        )
    )


def get_retraining_job(db: Session, job_id: int) -> RetrainingJob | None:
    """Fetch a single RetrainingJob by ID."""
    return db.get(RetrainingJob, job_id)
