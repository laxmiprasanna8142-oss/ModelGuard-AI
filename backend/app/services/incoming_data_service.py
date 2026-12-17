from io import BytesIO
from typing import Any

from fastapi import HTTPException, UploadFile, status
import numpy as np
import pandas as pd
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.models import Dataset, ModelVersion, PredictionRecord
from app.services.dataset_service import get_dataset_detail, load_reference_dataframe
from app.services.deployment_service import get_active_deployment, get_loaded_bundle
from app.services.prediction_service import attach_ground_truth, run_batch_predictions
from app.services.registry_service import get_model_version


def _resolve_model_and_dataset(
    db: Session,
    model_version_id: int | None,
) -> tuple[ModelVersion, Dataset | None]:
    if model_version_id is None:
        dep = get_active_deployment(db)
        model_version_id = dep.model_version_id
    version = get_model_version(db, model_version_id)
    dataset = get_dataset_detail(db, version.dataset_id) if version.dataset_id is not None else None
    return version, dataset


def ingest_incoming_batch_csv(
    db: Session,
    file: UploadFile,
    model_version_id: int | None = None,
) -> dict[str, Any]:
    """Ingest a new incoming production CSV batch, score it, and log prediction records."""
    filename = file.filename or "incoming.csv"
    if not filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Incoming data batch must be a CSV (.csv) file.",
        )

    content = file.file.read()
    if not content:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded incoming CSV file is empty.",
        )
    if len(content) > settings.max_upload_size_mb * 1024 * 1024:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="Incoming batch exceeds maximum upload size.",
        )

    try:
        df = pd.read_csv(BytesIO(content))
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unable to parse incoming CSV: {exc}",
        ) from exc

    if df.empty:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Incoming CSV contains 0 rows.",
        )

    version, dataset = _resolve_model_and_dataset(db, model_version_id)
    bundle = get_loaded_bundle(version)
    feature_cols: list[str] = list(bundle["feature_columns"])
    missing_cols = [c for c in feature_cols if c not in df.columns]
    if missing_cols:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Incoming CSV is missing model feature(s): {missing_cols}",
        )

    target_col = version.target_column or (dataset.target_column if dataset else None)
    has_target = bool(target_col and target_col in df.columns)
    expected_set = set(feature_cols) | ({target_col} if target_col else set())
    unexpected_columns = [c for c in df.columns if c not in expected_set]
    numeric_cols = set(bundle.get("numeric_columns", []))
    dtype_mismatches: list[str] = []
    for col in feature_cols:
        if col in numeric_cols and not pd.api.types.is_numeric_dtype(df[col]):
            coerced = pd.to_numeric(df[col], errors="coerce")
            if coerced.isna().sum() > df[col].isna().sum():
                dtype_mismatches.append(col)

    sub_df = df[feature_cols].astype(object)
    feature_records = sub_df.where(pd.notna(sub_df), None).to_dict(orient="records")

    saved_predictions = run_batch_predictions(
        db=db,
        records=feature_records,
        model_version_id=version.id,
    )

    labeled_count = 0
    if has_target and target_col:
        target_series = df[target_col]
        for rec, target_val in zip(saved_predictions, target_series):
            if pd.notna(target_val):
                val = target_val.item() if hasattr(target_val, "item") else target_val
                attach_ground_truth(db, rec.id, val)
                labeled_count += 1

    return {
        "model_version_id": version.id,
        "version_tag": version.version_tag,
        "rows_ingested": len(saved_predictions),
        "labeled_rows": labeled_count,
        "unlabeled_rows": len(saved_predictions) - labeled_count,
        "schema_changes": {
            "schema_changed": bool(unexpected_columns or dtype_mismatches),
            "unexpected_columns": unexpected_columns,
            "dtype_mismatches": dtype_mismatches,
        },
    }


def simulate_incoming_stream(
    db: Session,
    model_version_id: int | None = None,
    n_samples: int = 50,
    drift_intensity: str = "none",
    include_labels: bool = False,
) -> dict[str, Any]:
    """Generate a clearly marked simulated incoming stream from reference distribution."""
    version, dataset = _resolve_model_and_dataset(db, model_version_id)
    bundle = get_loaded_bundle(version)
    feature_cols: list[str] = list(bundle["feature_columns"])
    numeric_cols: list[str] = list(bundle.get("numeric_columns", []))
    categorical_cols: list[str] = list(bundle.get("categorical_columns", []))

    ref_df = load_reference_dataframe(dataset)
    sampled = ref_df.sample(n=n_samples, replace=len(ref_df) < n_samples, random_state=None).reset_index(drop=True)

    rng = np.random.default_rng()
    if drift_intensity in ("moderate", "severe"):
        shift_sigma = 0.9 if drift_intensity == "moderate" else 2.4
        col_fraction = 0.45 if drift_intensity == "moderate" else 0.85
        missing_prob = 0.04 if drift_intensity == "moderate" else 0.10

        n_num_shift = max(1, int(np.ceil(len(numeric_cols) * col_fraction))) if numeric_cols else 0
        for col in numeric_cols[:n_num_shift]:
            std_val = float(pd.to_numeric(ref_df[col], errors="coerce").std(ddof=0) or 1.0)
            col_vals = pd.to_numeric(sampled[col], errors="coerce").to_numpy(dtype=float)
            shifted = col_vals + shift_sigma * std_val + rng.normal(0, 0.25 * std_val, size=len(sampled))
            mask = rng.random(len(sampled)) < missing_prob
            sampled[col] = np.where(mask, np.nan, np.round(shifted, 4))

        if drift_intensity == "severe" and categorical_cols:
            for col in categorical_cols:
                cats = list(ref_df[col].dropna().astype(str).unique())
                if len(cats) >= 2:
                    sampled[col] = rng.choice([cats[-1]], size=len(sampled))

    sub_sampled = sampled[feature_cols].astype(object)
    records = sub_sampled.where(pd.notna(sub_sampled), None).to_dict(orient="records")
    saved = run_batch_predictions(db=db, records=records, model_version_id=version.id)

    labeled_count = 0
    if include_labels and dataset.target_column and dataset.target_column in sampled.columns:
        for rec, target_val in zip(saved, sampled[dataset.target_column]):
            if pd.notna(target_val):
                val = target_val.item() if hasattr(target_val, "item") else target_val
                attach_ground_truth(db, rec.id, val)
                labeled_count += 1

    return {
        "simulated": True,
        "drift_intensity": drift_intensity,
        "model_version_id": version.id,
        "rows_ingested": len(saved),
        "labeled_rows": labeled_count,
        "unlabeled_rows": len(saved) - labeled_count,
    }


def get_data_source_separation(
    db: Session,
    model_version_id: int | None = None,
) -> dict[str, Any]:
    """Return distinct Reference Dataset vs Incoming Production Data metadata."""
    version, dataset = _resolve_model_and_dataset(db, model_version_id)
    if dataset is not None:
        ref_df = load_reference_dataframe(dataset)
        ref_info = {
            "dataset_id": dataset.id,
            "name": dataset.name,
            "source_path": dataset.reference_path or dataset.file_path,
            "row_count": int(len(ref_df)),
            "feature_columns": version.feature_columns,
            "target_column": dataset.target_column,
            "missing_rate": dataset.missing_rate,
        }
    else:
        ext_name = (version.import_metadata or {}).get("external_dataset_name") or "External (No local CSV attached)"
        ref_info = {
            "dataset_id": None,
            "name": ext_name,
            "source_path": None,
            "row_count": 0,
            "feature_columns": version.feature_columns,
            "target_column": version.target_column,
            "missing_rate": None,
        }

    total_incoming = int(
        db.scalar(
            select(func.count(PredictionRecord.id)).where(
                PredictionRecord.model_version_id == version.id
            )
        )
        or 0
    )
    labeled_incoming = int(
        db.scalar(
            select(func.count(PredictionRecord.id)).where(
                PredictionRecord.model_version_id == version.id,
                PredictionRecord.is_labeled.is_(True),
            )
        )
        or 0
    )

    return {
        "model_version_id": version.id,
        "version_tag": version.version_tag,
        "reference_dataset": ref_info,
        "incoming_production_data": {
            "total_records": total_incoming,
            "labeled_records": labeled_incoming,
            "unlabeled_records": total_incoming - labeled_incoming,
        },
    }
