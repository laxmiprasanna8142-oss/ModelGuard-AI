from fastapi import APIRouter, Depends, File, Form, UploadFile
from sqlalchemy.orm import Session

from app.db.models import User
from app.db.session import get_db
from app.schemas.api import (
    DatasetDetailResponse,
    DatasetResponse,
    PreprocessDatasetRequest,
    TargetSelectionRequest,
)
from app.services.auth_service import get_optional_user, require_roles
from app.services.dataset_service import (
    get_dataset_detail,
    ingest_dataset_upload,
    list_datasets,
    preprocess_dataset,
    select_dataset_target,
)

router = APIRouter(prefix="/datasets", tags=["Datasets"])


@router.post("/upload", response_model=DatasetDetailResponse, status_code=201, summary="Upload and inspect CSV dataset")
def upload_dataset(
    file: UploadFile = File(...),
    name: str = Form(...),
    target_column: str | None = Form(default=None),
    task_type: str | None = Form(default=None),
    db: Session = Depends(get_db),
    current_user: User | None = Depends(require_roles("ml_engineer", "operator", "admin")),
) -> DatasetDetailResponse:
    """Validate CSV format/size, inspect rows/columns/quality, and register dataset."""
    dataset = ingest_dataset_upload(
        db=db,
        file=file,
        name=name,
        target_column=target_column or None,
        task_type=task_type or None,
        uploaded_by=current_user.id if current_user else None,
    )
    return DatasetDetailResponse.model_validate(dataset)


@router.get("", response_model=list[DatasetResponse], summary="List uploaded datasets")
def get_datasets(
    db: Session = Depends(get_db),
    _: User | None = Depends(get_optional_user),
) -> list[DatasetResponse]:
    """List all registered datasets."""
    return [DatasetResponse.model_validate(d) for d in list_datasets(db)]


@router.get("/{dataset_id}", response_model=DatasetDetailResponse, summary="Get dataset inspection & metadata")
def get_dataset(
    dataset_id: int,
    db: Session = Depends(get_db),
    _: User | None = Depends(get_optional_user),
) -> DatasetDetailResponse:
    """Retrieve dataset preview, column profiles, quality report, and preprocessing summary."""
    return DatasetDetailResponse.model_validate(get_dataset_detail(db, dataset_id))


@router.post("/{dataset_id}/target", summary="Select and validate target column")
def set_target_column(
    dataset_id: int,
    payload: TargetSelectionRequest,
    db: Session = Depends(get_db),
    _: User | None = Depends(get_optional_user),
) -> dict:
    """Validate target column and determine classification vs regression problem type."""
    result = select_dataset_target(
        db=db,
        dataset_id=dataset_id,
        target_column=payload.target_column,
        task_type=payload.task_type,
    )
    return {
        "dataset": DatasetDetailResponse.model_validate(result["dataset"]),
        "validation": result["validation"],
    }


@router.post("/{dataset_id}/preprocess", response_model=DatasetDetailResponse, summary="Preprocess and split dataset")
def run_preprocessing(
    dataset_id: int,
    payload: PreprocessDatasetRequest,
    db: Session = Depends(get_db),
    _: User | None = Depends(get_optional_user),
) -> DatasetDetailResponse:
    """Run leakage-free preprocessing, feature selection, and train/val/test splitting."""
    dataset = preprocess_dataset(
        db=db,
        dataset_id=dataset_id,
        config=payload.model_dump(),
    )
    return DatasetDetailResponse.model_validate(dataset)
