from fastapi import APIRouter, Depends, File, Form, Query, UploadFile
from sqlalchemy.orm import Session

from pydantic import BaseModel

from app.db.models import User
from app.db.session import get_db
from app.schemas.api import MLModelResponse, ModelVersionResponse
from app.services.auth_service import get_optional_user, require_roles
from app.services.explainability_service import compute_global_shap
from app.services.import_service import import_existing_model
from app.services.registry_service import (
    compare_model_versions,
    get_model_version,
    list_ml_models,
    list_model_versions,
    update_version_status,
)


class LifecycleStatusRequest(BaseModel):
    status: str

router = APIRouter(prefix="/models", tags=["Model Registry & Metrics"])


@router.get("", response_model=list[MLModelResponse], summary="List ML models and versions")
def get_models(
    db: Session = Depends(get_db),
    _: User | None = Depends(get_optional_user),
) -> list[MLModelResponse]:
    """List all registered logical ML models along with their versions."""
    return [MLModelResponse.model_validate(m) for m in list_ml_models(db)]


@router.get("/versions", response_model=list[ModelVersionResponse], summary="List model versions")
def get_versions(
    model_id: int | None = Query(default=None),
    status: str | None = Query(default=None),
    origin: str | None = Query(default=None),
    db: Session = Depends(get_db),
    _: User | None = Depends(get_optional_user),
) -> list[ModelVersionResponse]:
    """List registered model versions optionally filtered by model_id, status, or origin."""
    return [
        ModelVersionResponse.model_validate(v)
        for v in list_model_versions(
            db, model_id=model_id, status_filter=status, origin_filter=origin
        )
    ]


@router.post("/import", response_model=ModelVersionResponse, status_code=201, summary="Validate and register an imported Scikit-learn Joblib model")
def import_model_endpoint(
    file: UploadFile = File(...),
    model_name: str = Form(...),
    algorithm: str = Form(...),
    task_type: str = Form(...),
    expected_features: str = Form(...),
    sample_input_json: str = Form(...),
    description: str | None = Form(default=None),
    numeric_features: str | None = Form(default=None),
    categorical_features: str | None = Form(default=None),
    target_column: str | None = Form(default=None),
    dataset_id: int | None = Form(default=None),
    dataset_name: str | None = Form(default=None),
    metrics_json: str | None = Form(default=None),
    model_version_label: str | None = Form(default=None),
    framework_version: str | None = Form(default=None),
    dependency_versions_json: str | None = Form(default=None),
    expected_checksum: str | None = Form(default=None),
    db: Session = Depends(get_db),
    current_user: User | None = Depends(require_roles("ml_engineer", "operator", "admin")),
) -> ModelVersionResponse:
    """Safely validate and register a pre-trained Scikit-learn Joblib pipeline into the unified registry."""
    version = import_existing_model(
        db=db,
        file=file,
        model_name=model_name,
        algorithm=algorithm,
        task_type=task_type,
        expected_features_raw=expected_features,
        sample_input_raw=sample_input_json,
        description=description,
        numeric_features_raw=numeric_features,
        categorical_features_raw=categorical_features,
        target_column=target_column,
        dataset_id=dataset_id,
        dataset_name=dataset_name,
        metrics_json=metrics_json,
        model_version_label=model_version_label,
        framework_version=framework_version,
        dependency_versions_json=dependency_versions_json,
        expected_checksum=expected_checksum,
        created_by=current_user.id if current_user else None,
    )
    return ModelVersionResponse.model_validate(version)


@router.get("/versions/compare", summary="Compare two model versions")
def compare_versions(
    champion_id: int = Query(...),
    challenger_id: int = Query(...),
    min_delta: float = Query(default=0.0),
    db: Session = Depends(get_db),
    _: User | None = Depends(get_optional_user),
) -> dict:
    """Compare champion and challenger model metrics."""
    return compare_model_versions(db, champion_id, challenger_id, min_delta=min_delta)


@router.get("/versions/{version_id}/metrics", summary="View model version evaluation metrics")
def get_version_metrics(
    version_id: int,
    db: Session = Depends(get_db),
    _: User | None = Depends(get_optional_user),
) -> dict:
    """Return full evaluation metrics and metadata for a specific model version."""
    version = get_model_version(db, version_id)
    return {
        "version_id": version.id,
        "version_tag": version.version_tag,
        "algorithm": version.algorithm,
        "task_type": version.task_type,
        "status": version.status,
        "primary_metric_name": version.primary_metric_name,
        "primary_metric_value": version.primary_metric_value,
        "training_duration_ms": version.training_duration_ms,
        "feature_columns": version.feature_columns,
        "target_column": version.target_column,
        "feature_importance": version.feature_importance,
        "preprocessing_info": version.preprocessing_info,
        "metrics": version.metrics,
        "hyperparameters": version.hyperparameters,
    }


@router.get("/versions/{version_id}/explain", summary="Compute global SHAP explainability")
def explain_version_global(
    version_id: int,
    max_samples: int = Query(default=60, ge=10, le=200),
    db: Session = Depends(get_db),
    _: User | None = Depends(get_optional_user),
) -> dict:
    """Compute global SHAP feature attributions across a reference sample."""
    return compute_global_shap(db, version_id=version_id, max_samples=max_samples)


@router.patch("/versions/{version_id}/status", response_model=ModelVersionResponse, summary="Update model lifecycle status")
def patch_version_status(
    version_id: int,
    payload: LifecycleStatusRequest,
    db: Session = Depends(get_db),
    _: User | None = Depends(require_roles("ml_engineer", "operator", "admin")),
) -> ModelVersionResponse:
    """Update a model version's lifecycle status."""
    return ModelVersionResponse.model_validate(
        update_version_status(db, version_id=version_id, new_status=payload.status)
    )
