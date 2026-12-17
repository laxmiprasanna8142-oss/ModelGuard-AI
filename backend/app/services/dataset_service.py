from pathlib import Path
from typing import Any
from uuid import uuid4

from fastapi import HTTPException, UploadFile, status
import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.core.config import settings
from app.db.models import Dataset, DatasetColumn
from app.services.preprocessing_service import (
    inspect_dataframe,
    profile_columns,
    run_preprocessing_pipeline,
    validate_and_infer_target,
)


def ingest_dataset_upload(
    db: Session,
    file: UploadFile,
    name: str,
    target_column: str | None = None,
    task_type: str | None = None,
    uploaded_by: int | None = None,
) -> Dataset:
    """Validate file format & size, inspect CSV with Pandas, and register raw dataset."""
    filename = file.filename or "dataset.csv"
    if not filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only CSV (.csv) files are supported.",
        )

    content = file.file.read()
    if not content:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded CSV file is empty.",
        )

    max_bytes = settings.max_upload_size_mb * 1024 * 1024
    if len(content) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"CSV file exceeds maximum allowed size of {settings.max_upload_size_mb} MB.",
        )

    raw_dir = Path(settings.storage_dir) / "datasets" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_path = raw_dir / f"{uuid4().hex}_{Path(filename).name}"
    raw_path.write_bytes(content)

    try:
        df = pd.read_csv(raw_path)
    except Exception as exc:
        raw_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unable to parse CSV file: {exc}",
        ) from exc

    if len(df) < 15 or len(df.columns) < 2:
        raw_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Dataset must contain at least 15 rows and 2 columns.",
        )

    resolved_target: str | None = None
    resolved_task: str | None = None
    prep_status = "RAW"

    if target_column:
        validation = validate_and_infer_target(df, target_column, task_type)
        resolved_target = validation["target_column"]
        resolved_task = validation["task_type"]
        prep_status = "TARGET_SELECTED"

    inspection = inspect_dataframe(df)
    total_cells = max(len(df) * len(df.columns), 1)
    missing_rate = round(float(inspection["total_missing"] / total_cells), 6)

    dataset = Dataset(
        name=name.strip(),
        filename=Path(filename).name,
        file_path=str(raw_path),
        reference_path=str(raw_path),
        target_column=resolved_target,
        task_type=resolved_task,
        row_count=inspection["row_count"],
        feature_count=int(len(df.columns) - (1 if resolved_target else 0)),
        missing_rate=missing_rate,
        duplicate_count=inspection["duplicate_count"],
        invalid_value_count=inspection["invalid_value_count"],
        preview_rows=inspection["preview_rows"],
        quality_report=inspection,
        preprocessing_status=prep_status,
        uploaded_by=uploaded_by,
    )
    db.add(dataset)
    db.flush()

    for prof in profile_columns(df, resolved_target):
        db.add(DatasetColumn(dataset_id=dataset.id, **prof))

    db.commit()
    return get_dataset_detail(db, dataset.id)


def select_dataset_target(
    db: Session,
    dataset_id: int,
    target_column: str,
    task_type: str | None = None,
) -> dict[str, Any]:
    """Validate and bind the target column and problem type (classification/regression)."""
    dataset = get_dataset_detail(db, dataset_id)
    df = load_raw_dataframe(dataset)
    validation = validate_and_infer_target(df, target_column, task_type)

    dataset.target_column = validation["target_column"]
    dataset.task_type = validation["task_type"]
    dataset.feature_count = int(len(df.columns) - 1)
    if dataset.preprocessing_status == "RAW":
        dataset.preprocessing_status = "TARGET_SELECTED"

    for col in dataset.columns:
        if col.column_name == target_column:
            col.role = "target"
        elif col.role == "target":
            col.role = (
                "numeric"
                if col.column_name in dataset.quality_report.get("numeric_columns", [])
                else "categorical"
            )

    db.commit()
    db.refresh(dataset)
    return {"dataset": get_dataset_detail(db, dataset.id), "validation": validation}


def preprocess_dataset(
    db: Session,
    dataset_id: int,
    config: dict[str, Any],
) -> Dataset:
    """Run leakage-free preprocessing, train/val/test splitting, and persist artifacts."""
    dataset = get_dataset_detail(db, dataset_id)
    df = load_raw_dataframe(dataset)

    target_column = config.get("target_column") or dataset.target_column
    if not target_column:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Select and validate a target column before preprocessing.",
        )

    validation = validate_and_infer_target(
        df, target_column, config.get("task_type") or dataset.task_type
    )
    dataset.target_column = validation["target_column"]
    dataset.task_type = validation["task_type"]

    processed_dir = Path(settings.storage_dir) / "datasets" / "processed"
    result = run_preprocessing_pipeline(
        df=df,
        target_column=dataset.target_column,
        task_type=dataset.task_type,
        config=config,
        output_dir=processed_dir,
        dataset_id=dataset.id,
    )

    dataset.train_path = result["train_path"]
    dataset.val_path = result["val_path"]
    dataset.test_path = result["test_path"]
    dataset.reference_path = result["reference_path"]
    dataset.preprocessor_path = result["preprocessor_path"]
    dataset.preprocessing_config = config
    dataset.preprocessing_summary = result["summary"]
    dataset.preprocessing_status = "PREPROCESSED"
    dataset.feature_count = len(result["summary"]["selected_features"])

    db.commit()
    return get_dataset_detail(db, dataset.id)


def list_datasets(db: Session) -> list[Dataset]:
    """Return all registered datasets ordered newest first."""
    return list(db.scalars(select(Dataset).order_by(Dataset.created_at.desc())))


def get_dataset_detail(db: Session, dataset_id: int) -> Dataset:
    """Fetch a single dataset with its column profiles."""
    stmt = (
        select(Dataset)
        .options(selectinload(Dataset.columns))
        .where(Dataset.id == dataset_id)
    )
    dataset = db.scalar(stmt)
    if not dataset:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Dataset {dataset_id} not found.",
        )
    return dataset


def load_raw_dataframe(dataset: Dataset) -> pd.DataFrame:
    """Load the original uploaded CSV for inspection or preprocessing."""
    path = Path(dataset.file_path)
    if not path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Raw dataset file missing on disk: {path}",
        )
    return pd.read_csv(path)


def load_reference_dataframe(dataset: Dataset) -> pd.DataFrame:
    """Load the cleaned reference baseline CSV (training split if preprocessed)."""
    path = Path(dataset.reference_path or dataset.file_path)
    if not path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Dataset file missing on disk: {path}",
        )
    return pd.read_csv(path)
