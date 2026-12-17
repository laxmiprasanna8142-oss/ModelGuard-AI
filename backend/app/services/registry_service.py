from fastapi import HTTPException, status
from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload

from app.core.lifecycle import ModelLifecycleStatus
from app.db.models import MLModel, ModelVersion
from app.services.evaluation_service import compare_champion_challenger


def get_or_create_ml_model(
    db: Session,
    name: str,
    dataset_id: int | None,
    task_type: str,
    created_by: int | None = None,
    origin: str = "TRAINED",
    description: str | None = None,
) -> MLModel:
    """Return existing logical MLModel for name+dataset+origin or create a new record."""
    if dataset_id is not None:
        existing = db.scalar(
            select(MLModel).where(
                MLModel.name == name.strip(),
                MLModel.dataset_id == dataset_id,
            )
        )
    else:
        existing = db.scalar(
            select(MLModel).where(
                MLModel.name == name.strip(),
                MLModel.dataset_id.is_(None),
                MLModel.origin == origin,
            )
        )
    if existing:
        if description and not existing.description:
            existing.description = description
        return existing

    ml_model = MLModel(
        name=name.strip(),
        dataset_id=dataset_id,
        origin=origin,
        task_type=task_type,
        description=description,
        created_by=created_by,
    )
    db.add(ml_model)
    db.flush()
    return ml_model


def get_next_version_number(db: Session, model_id: int) -> int:
    """Compute next sequential integer version for a logical MLModel."""
    current_max = db.scalar(
        select(func.max(ModelVersion.version_number)).where(ModelVersion.model_id == model_id)
    )
    return int(current_max or 0) + 1


def list_ml_models(db: Session) -> list[MLModel]:
    """List all MLModels with eager-loaded versions."""
    stmt = (
        select(MLModel)
        .options(selectinload(MLModel.versions))
        .order_by(MLModel.created_at.desc())
    )
    return list(db.scalars(stmt))


def list_model_versions(
    db: Session,
    model_id: int | None = None,
    status_filter: str | None = None,
    origin_filter: str | None = None,
) -> list[ModelVersion]:
    """List model versions optionally filtered by model_id, status, or origin (TRAINED/IMPORTED)."""
    stmt = select(ModelVersion).order_by(ModelVersion.created_at.desc())
    if model_id is not None:
        stmt = stmt.where(ModelVersion.model_id == model_id)
    if status_filter:
        stmt = stmt.where(ModelVersion.status.ilike(status_filter.strip()))
    if origin_filter:
        stmt = stmt.where(ModelVersion.origin == origin_filter.strip().upper())
    return list(db.scalars(stmt))


def update_version_status(
    db: Session,
    version_id: int,
    new_status: str,
) -> ModelVersion:
    """Validate and update a model version's lifecycle status."""
    valid_map = {item.value.lower(): item.value for item in ModelLifecycleStatus}
    resolved = valid_map.get(new_status.strip().lower())
    if not resolved:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid lifecycle status '{new_status}'. Supported: {[s.value for s in ModelLifecycleStatus]}",
        )
    version = get_model_version(db, version_id)
    version.status = resolved
    db.commit()
    db.refresh(version)
    return version


def get_model_version(db: Session, version_id: int) -> ModelVersion:
    """Fetch a single ModelVersion or raise 404."""
    version = db.get(ModelVersion, version_id)
    if not version:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Model version {version_id} not found.",
        )
    return version


def compare_model_versions(
    db: Session,
    champion_version_id: int,
    challenger_version_id: int,
    min_delta: float = 0.0,
) -> dict:
    """Compare two registered model versions side-by-side."""
    champion = get_model_version(db, champion_version_id)
    challenger = get_model_version(db, challenger_version_id)
    if champion.primary_metric_value is None or challenger.primary_metric_value is None:
        return {
            "champion_version": champion.version_tag,
            "challenger_version": challenger.version_tag,
            "champion_metrics": champion.metrics,
            "challenger_metrics": challenger.metrics,
            "metric_name": champion.primary_metric_name,
            "champion_value": champion.primary_metric_value,
            "challenger_value": challenger.primary_metric_value,
            "improvement_delta": None,
            "min_required_delta": round(float(min_delta), 6),
            "passed_gate": False,
            "note": "Baseline evaluation metrics unavailable for one or both imported versions; run evaluation on shared labeled data first.",
        }
    comparison = compare_champion_challenger(
        champion_metric=champion.primary_metric_value,
        challenger_metric=challenger.primary_metric_value,
        metric_name=champion.primary_metric_name,
        min_improvement_delta=min_delta,
    )
    return {
        "champion_version": champion.version_tag,
        "challenger_version": challenger.version_tag,
        "champion_metrics": champion.metrics,
        "challenger_metrics": challenger.metrics,
        **comparison,
    }
