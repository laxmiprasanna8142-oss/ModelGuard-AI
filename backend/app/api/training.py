from fastapi import APIRouter, BackgroundTasks, Depends
from sqlalchemy.orm import Session

from app.db.models import User
from app.db.session import get_db
from app.schemas.api import (
    AutoMLStartRequest,
    ModelVersionResponse,
    MultiModelCompareRequest,
    TrainingJobResponse,
    TrainingStartRequest,
)
from app.services.auth_service import get_optional_user, require_roles
from app.services.training_service import (
    cancel_training_job,
    compare_and_train_models,
    create_automl_job,
    create_training_job,
    execute_training_job_background,
    execute_training_job_with_session,
    get_supported_algorithms,
    get_training_job,
    list_training_jobs,
)

router = APIRouter(prefix="/training", tags=["Model Training"])


@router.get("/algorithms/{task_type}", summary="List supported algorithms for task type")
def list_algorithms(
    task_type: str,
    _: User | None = Depends(get_optional_user),
) -> list[dict]:
    """Return supported Scikit-learn algorithms and defaults for classification or regression."""
    return get_supported_algorithms(task_type)


@router.post("/start", response_model=TrainingJobResponse, status_code=202, summary="Start model training")
def start_training(
    payload: TrainingStartRequest,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
    current_user: User | None = Depends(require_roles("ml_engineer", "operator", "admin")),
) -> TrainingJobResponse:
    """Queue a Scikit-learn training job (or run synchronously when run_sync=true)."""
    job = create_training_job(
        db=db,
        dataset_id=payload.dataset_id,
        model_name=payload.model_name,
        task_type=payload.task_type,
        algorithm=payload.algorithm,
        hyperparameters=payload.hyperparameters,
        test_size=payload.test_size,
        started_by=current_user.id if current_user else None,
    )
    if payload.run_sync:
        job = execute_training_job_with_session(db, job.id)
    else:
        background_tasks.add_task(execute_training_job_background, job.id)
    return TrainingJobResponse.model_validate(job)


@router.post("/compare", status_code=201, summary="Train and compare multiple algorithms")
def compare_models_training(
    payload: MultiModelCompareRequest,
    db: Session = Depends(get_db),
    current_user: User | None = Depends(require_roles("ml_engineer", "operator", "admin")),
) -> dict:
    """Train multiple algorithms on the same dataset and select the best by validation metric."""
    result = compare_and_train_models(
        db=db,
        dataset_id=payload.dataset_id,
        model_name=payload.model_name,
        task_type=payload.task_type,
        algorithms=payload.algorithms,
        test_size=payload.test_size,
        hyperparameters_by_algorithm=payload.hyperparameters_by_algorithm,
        created_by=current_user.id if current_user else None,
    )
    return {
        "dataset_id": result["dataset_id"],
        "task_type": result["task_type"],
        "selection_metric": result["selection_metric"],
        "best_version": ModelVersionResponse.model_validate(result["best_version"]),
        "candidates": [ModelVersionResponse.model_validate(v) for v in result["candidates"]],
    }


@router.post("/automl", response_model=TrainingJobResponse, status_code=202, summary="Start Quick or Advanced AutoML training")
def start_automl_training(
    payload: AutoMLStartRequest,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
    current_user: User | None = Depends(require_roles("ml_engineer", "operator", "admin")),
) -> TrainingJobResponse:
    """Queue a 6-stage Quick AutoML or Advanced comparison job with time budget & CV support."""
    job = create_automl_job(
        db=db,
        dataset_id=payload.dataset_id,
        model_name=payload.model_name,
        target_column=payload.target_column,
        task_type=payload.task_type,
        mode=payload.mode,
        algorithms=payload.algorithms,
        test_size=payload.test_size,
        hyperparameters_by_algorithm=payload.hyperparameters_by_algorithm,
        preprocessing_config=(
            payload.preprocessing_config.model_dump() if payload.preprocessing_config else None
        ),
        time_budget_seconds=payload.time_budget_seconds,
        cv_folds=payload.cv_folds,
        tuning_mode=payload.tuning_mode,
        sample_size=payload.sample_size,
        started_by=current_user.id if current_user else None,
    )
    if payload.run_sync:
        job = execute_training_job_with_session(db, job.id)
    else:
        background_tasks.add_task(execute_training_job_background, job.id)
    return TrainingJobResponse.model_validate(job)


@router.post("/{job_id}/cancel", response_model=TrainingJobResponse, summary="Cancel a queued or running training job")
def cancel_training(
    job_id: int,
    db: Session = Depends(get_db),
    _: User | None = Depends(require_roles("ml_engineer", "operator", "admin")),
) -> TrainingJobResponse:
    """Signal a queued or active training/AutoML job to cancel cleanly."""
    return TrainingJobResponse.model_validate(cancel_training_job(db, job_id))


@router.get("", response_model=list[TrainingJobResponse], summary="List training jobs")
def get_training_jobs(
    db: Session = Depends(get_db),
    _: User | None = Depends(get_optional_user),
) -> list[TrainingJobResponse]:
    """List all training jobs newest first."""
    return [TrainingJobResponse.model_validate(j) for j in list_training_jobs(db)]


@router.get("/{job_id}", response_model=TrainingJobResponse, summary="Check training job status")
def get_training_status(
    job_id: int,
    db: Session = Depends(get_db),
    _: User | None = Depends(get_optional_user),
) -> TrainingJobResponse:
    """Return status and resulting model version ID of a training job."""
    return TrainingJobResponse.model_validate(get_training_job(db, job_id))
