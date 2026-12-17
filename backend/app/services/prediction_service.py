from datetime import datetime, timezone
import math
import time
from typing import Any

from fastapi import HTTPException, status
import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.lifecycle import ModelLifecycleStatus
from app.db.models import Deployment, ModelVersion, PredictionRecord, WatchdogSettings
from app.services.deployment_service import get_active_deployment, get_loaded_bundle
from app.services.registry_service import get_model_version
from app.services.unexpected_data_service import (
    inspect_records_for_anomalies,
    record_unexpected_event,
)


def _to_python_scalar(value: Any) -> Any:
    if hasattr(value, "item"):
        return value.item()
    return value


def _resolve_serving_target(
    db: Session,
    model_version_id: int | None,
) -> tuple[ModelVersion, Deployment | None]:
    if model_version_id is not None:
        version = get_model_version(db, model_version_id)
        if version.status == ModelLifecycleStatus.REJECTED.value:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Rejected model versions cannot serve predictions.",
            )
        deployment = db.scalar(
            select(Deployment).where(
                Deployment.model_version_id == version.id,
                Deployment.is_active.is_(True),
            )
        )
        return version, deployment

    deployment = get_active_deployment(db)
    version = get_model_version(db, deployment.model_version_id)
    return version, deployment


def _validate_and_normalize_records(
    records: list[dict[str, Any]],
    expected_columns: list[str],
    numeric_columns: list[str],
    categorical_columns: list[str],
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Validate incoming prediction payloads against the model's exact training schema."""
    if not records:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="At least one feature record is required.",
        )

    numeric_set = set(numeric_columns)
    categorical_set = set(categorical_columns)
    normalized_rows: list[dict[str, Any]] = []

    for row_idx, row in enumerate(records):
        if not isinstance(row, dict):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Record #{row_idx + 1} must be a JSON object of feature key-value pairs.",
            )

        missing_cols = [col for col in expected_columns if col not in row]
        if missing_cols:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Record #{row_idx + 1} is missing required feature(s): {missing_cols}",
            )

        clean_row: dict[str, Any] = {}
        for col in expected_columns:
            raw_val = row[col]
            if raw_val is None or (isinstance(raw_val, str) and raw_val.strip() == ""):
                clean_row[col] = None
                continue

            if col in numeric_set:
                try:
                    num_val = float(raw_val)
                except (TypeError, ValueError) as exc:
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail=(
                            f"Record #{row_idx + 1}, feature '{col}' expects a numeric value, "
                            f"received {raw_val!r}."
                        ),
                    ) from exc
                if math.isnan(num_val) or math.isinf(num_val):
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail=f"Record #{row_idx + 1}, feature '{col}' cannot be NaN or Inf.",
                    )
                clean_row[col] = num_val
            elif col in categorical_set:
                clean_row[col] = str(raw_val)
            else:
                clean_row[col] = raw_val

        normalized_rows.append(clean_row)

    input_df = pd.DataFrame(normalized_rows, columns=expected_columns)
    for col in numeric_columns:
        if col in input_df.columns:
            input_df[col] = pd.to_numeric(input_df[col], errors="coerce")

    return input_df, normalized_rows


def _validate_and_normalize_records_with_audit(
    db: Session,
    version: ModelVersion,
    records: list[dict[str, Any]],
    expected_columns: list[str],
    numeric_columns: list[str],
    categorical_columns: list[str],
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Run schema normalization and persist a Schema Invalid event if validation rejects the payload."""
    try:
        return _validate_and_normalize_records(
            records=records,
            expected_columns=expected_columns,
            numeric_columns=numeric_columns,
            categorical_columns=categorical_columns,
        )
    except HTTPException as exc:
        record_unexpected_event(
            db=db,
            version=version,
            event_status="Schema Invalid",
            severity="WARNING",
            check_source="schema_validation",
            affected_features=[c for c in expected_columns if records and isinstance(records[0], dict) and c not in records[0]],
            explanation=str(exc.detail),
            details={"batch_size": len(records) if isinstance(records, list) else 0},
            commit=True,
        )
        raise


def run_single_prediction(
    db: Session,
    features: dict[str, Any],
    model_version_id: int | None = None,
) -> PredictionRecord:
    """Execute single-record inference and log raw inputs + prediction to PostgreSQL."""
    return run_batch_predictions(db, [features], model_version_id=model_version_id)[0]


def run_batch_predictions(
    db: Session,
    records: list[dict[str, Any]],
    model_version_id: int | None = None,
) -> list[PredictionRecord]:
    """Validate inputs, run the persisted Scikit-learn Joblib pipeline, and log predictions."""
    version, deployment = _resolve_serving_target(db, model_version_id)
    bundle = get_loaded_bundle(version)
    pipeline = bundle["pipeline"]
    expected_columns: list[str] = list(bundle["feature_columns"])
    numeric_columns: list[str] = list(bundle.get("numeric_columns", []))
    categorical_columns: list[str] = list(bundle.get("categorical_columns", []))

    input_df, normalized_rows = _validate_and_normalize_records_with_audit(
        db=db,
        version=version,
        records=records,
        expected_columns=expected_columns,
        numeric_columns=numeric_columns,
        categorical_columns=categorical_columns,
    )

    start = time.perf_counter()
    preds = pipeline.predict(input_df)
    probas = pipeline.predict_proba(input_df) if hasattr(pipeline, "predict_proba") else None
    elapsed_ms = round((time.perf_counter() - start) * 1000.0, 3)
    per_row_latency = round(elapsed_ms / max(len(normalized_rows), 1), 3)

    cfg = db.get(WatchdogSettings, 1)
    low_conf_thresh = float(cfg.low_confidence_threshold) if cfg else 0.60
    anomaly_checks = inspect_records_for_anomalies(
        db=db,
        version=version,
        input_df=input_df,
        feature_columns=expected_columns,
        numeric_columns=numeric_columns,
        categorical_columns=categorical_columns,
        probas=probas,
        low_conf_threshold=low_conf_thresh,
    )

    classes = (
        [_to_python_scalar(c) for c in pipeline.classes_]
        if hasattr(pipeline, "classes_")
        else None
    )

    saved_records: list[PredictionRecord] = []
    ood_features: set[str] = set()
    ood_count = 0
    low_conf_count = 0
    range_warn_features: set[str] = set()
    range_warn_count = 0
    sample_notes: list[str] = []

    for idx, row_features in enumerate(normalized_rows):
        prob_dict: dict[str, Any] | None = None
        if probas is not None and classes is not None:
            prob_dict = {
                str(cls): round(float(probas[idx][c_idx]), 6)
                for c_idx, cls in enumerate(classes)
            }

        pred_val = _to_python_scalar(preds[idx])
        if version.task_type == "regression" and isinstance(pred_val, (int, float)):
            pred_val = round(float(pred_val), 6)

        check = anomaly_checks[idx]
        if check["is_ood"]:
            ood_count += 1
            ood_features.update(check["affected_features"])
        if check["low_confidence"]:
            low_conf_count += 1
        if check["detection_status"] == "Warning":
            range_warn_count += 1
            range_warn_features.update(check["affected_features"])
        if len(sample_notes) < 3 and check["notes"]:
            sample_notes.extend(check["notes"][:2])

        rec = PredictionRecord(
            deployment_id=deployment.id if deployment else None,
            model_version_id=version.id,
            input_features=row_features,
            predicted_value=pred_val,
            prediction_probabilities=prob_dict,
            prediction_confidence=check["prediction_confidence"],
            anomaly_score=check["anomaly_score"],
            is_ood=check["is_ood"],
            detection_status=check["detection_status"],
            latency_ms=per_row_latency,
        )
        db.add(rec)
        saved_records.append(rec)

    if version.status == ModelLifecycleStatus.DEPLOYED.value:
        version.status = ModelLifecycleStatus.MONITORING.value

    db.flush()
    first_rec_id = saved_records[0].id if len(saved_records) == 1 else None
    if ood_count > 0:
        record_unexpected_event(
            db=db,
            version=version,
            event_status="Out-of-Distribution",
            severity="WARNING",
            check_source="isolation_forest_ood",
            affected_features=sorted(ood_features),
            explanation=(
                f"Detected {ood_count} out-of-distribution sample(s) via IsolationForest. "
                + ("; ".join(sample_notes[:3]) if sample_notes else "Input deviates from training distribution.")
            ),
            details={"ood_count": ood_count, "batch_size": len(saved_records)},
            prediction_record_id=first_rec_id,
        )
    elif range_warn_count > 0:
        record_unexpected_event(
            db=db,
            version=version,
            event_status="Warning",
            severity="WARNING",
            check_source="schema_validation",
            affected_features=sorted(range_warn_features),
            explanation=(
                f"{range_warn_count} record(s) contained out-of-range or unseen category values: "
                + "; ".join(sample_notes[:3])
            ),
            details={"out_of_range_count": range_warn_count, "batch_size": len(saved_records)},
            prediction_record_id=first_rec_id,
        )
    if low_conf_count > 0:
        record_unexpected_event(
            db=db,
            version=version,
            event_status="Low Prediction Confidence",
            severity="INFO",
            check_source="prediction_confidence",
            affected_features=[],
            explanation=(
                f"{low_conf_count} classification prediction(s) below confidence threshold ({low_conf_thresh:.2f}). "
                "Note: raw model probabilities may be uncalibrated."
            ),
            details={"low_confidence_count": low_conf_count, "threshold": low_conf_thresh},
            prediction_record_id=first_rec_id,
        )

    db.commit()
    for rec in saved_records:
        db.refresh(rec)
    return saved_records


def attach_ground_truth(
    db: Session,
    record_id: int,
    actual_value: Any,
) -> PredictionRecord:
    """Attach delayed ground-truth label to an existing prediction record."""
    record = db.get(PredictionRecord, record_id)
    if not record:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Prediction record {record_id} not found.",
        )
    record.actual_value = actual_value
    record.is_labeled = True
    record.labeled_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(record)
    return record


def list_prediction_records(
    db: Session,
    model_version_id: int | None = None,
    limit: int = 100,
) -> list[PredictionRecord]:
    """List logged predictions newest first."""
    stmt = select(PredictionRecord).order_by(PredictionRecord.created_at.desc()).limit(limit)
    if model_version_id is not None:
        stmt = stmt.where(PredictionRecord.model_version_id == model_version_id)
    return list(db.scalars(stmt))
