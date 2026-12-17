from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.db.models import User
from app.db.session import get_db
from app.schemas.api import DeployRequest, DeploymentResponse
from app.services.auth_service import get_optional_user, require_roles
from app.services.deployment_service import (
    deploy_model_version,
    get_active_deployment,
    list_deployments,
    list_deployments_detailed,
    rollback_deployment,
)

router = APIRouter(prefix="/deployments", tags=["Model Deployment"])


@router.post("/deploy", response_model=DeploymentResponse, status_code=201, summary="Deploy a model version")
def deploy(
    payload: DeployRequest,
    db: Session = Depends(get_db),
    current_user: User | None = Depends(require_roles("ml_engineer", "operator", "admin")),
) -> DeploymentResponse:
    """Promote a trained model version to active production serving."""
    deployment = deploy_model_version(
        db=db,
        model_version_id=payload.model_version_id,
        deployed_by=current_user.id if current_user else None,
        notes=payload.notes,
    )
    return DeploymentResponse.model_validate(deployment)


@router.get("", response_model=list[DeploymentResponse], summary="List deployment history")
def get_deployments(
    active_only: bool = Query(default=False),
    db: Session = Depends(get_db),
    _: User | None = Depends(get_optional_user),
) -> list[DeploymentResponse]:
    """List active and historical model deployments."""
    return [DeploymentResponse.model_validate(d) for d in list_deployments(db, active_only=active_only)]


@router.get("/detailed", summary="List deployments with model schemas")
def get_deployments_detailed(
    active_only: bool = Query(default=False),
    db: Session = Depends(get_db),
    _: User | None = Depends(get_optional_user),
) -> list[dict]:
    """List deployments enriched with model metadata and expected prediction input schema."""
    return list_deployments_detailed(db, active_only=active_only)


@router.get("/active", response_model=DeploymentResponse, summary="Get active production deployment")
def active_deployment(
    model_id: int | None = Query(default=None),
    db: Session = Depends(get_db),
    _: User | None = Depends(get_optional_user),
) -> DeploymentResponse:
    """Return the currently active model deployment."""
    return DeploymentResponse.model_validate(get_active_deployment(db, model_id=model_id))


@router.post("/rollback/{deployment_id}", response_model=DeploymentResponse, summary="Rollback to prior deployment")
def rollback(
    deployment_id: int,
    db: Session = Depends(get_db),
    current_user: User | None = Depends(require_roles("ml_engineer", "operator", "admin")),
) -> DeploymentResponse:
    """Re-activate a previous deployment's model version."""
    dep = rollback_deployment(
        db=db,
        deployment_id=deployment_id,
        deployed_by=current_user.id if current_user else None,
    )
    return DeploymentResponse.model_validate(dep)
