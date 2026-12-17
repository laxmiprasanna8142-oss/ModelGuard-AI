from datetime import datetime, timezone
from pathlib import Path
from threading import RLock
from typing import Any

from fastapi import HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.lifecycle import ACTIVE_SERVING_STATUSES, ModelLifecycleStatus
from app.db.models import Deployment, MLModel, ModelVersion
from app.services.alert_service import create_alert
from app.services.registry_service import get_model_version
from app.utils.storage import load_joblib_bundle


_MODEL_CACHE_LOCK = RLock()
_LOADED_BUNDLES: dict[str, dict[str, Any]] = {}


def get_loaded_bundle(version: ModelVersion) -> dict[str, Any]:
    """Load and cache the Joblib bundle for a ModelVersion in a thread-safe manner."""
    cache_key = f"{version.artifact_path}:{version.artifact_checksum}"
    with _MODEL_CACHE_LOCK:
        cached = _LOADED_BUNDLES.get(cache_key)
        if cached is not None:
            return cached
        bundle = load_joblib_bundle(Path(version.artifact_path))
        _LOADED_BUNDLES[cache_key] = bundle
        return bundle


def deploy_model_version(
    db: Session,
    model_version_id: int,
    deployed_by: int | None = None,
    notes: str | None = None,
) -> Deployment:
    """Promote a ModelVersion to active production deployment and archive prior active version."""
    version = get_model_version(db, model_version_id)
    if version.status == ModelLifecycleStatus.REJECTED.value:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Cannot deploy a model version marked Rejected by the evaluation gate.",
        )

    # Verify Joblib artifact exists and loads cleanly before switching traffic
    try:
        get_loaded_bundle(version)
    except Exception as exc:
        create_alert(
            db=db,
            severity="CRITICAL",
            category="DEPLOYMENT",
            alert_type="DEPLOYMENT_FAILURE",
            title=f"Deployment Failed for {version.version_tag}",
            message=f"Unable to load Joblib artifact: {exc}",
            model_id=version.model_id,
            model_version_id=version.id,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Model artifact could not be loaded: {exc}",
        ) from exc

    now = datetime.now(timezone.utc)
    active_deployments = list(
        db.scalars(
            select(Deployment).where(
                Deployment.model_id == version.model_id,
                Deployment.is_active.is_(True),
            )
        )
    )
    for dep in active_deployments:
        dep.is_active = False
        dep.deactivated_at = now
        old_ver = db.get(ModelVersion, dep.model_version_id)
        if old_ver and old_ver.id != version.id and old_ver.status in ACTIVE_SERVING_STATUSES:
            old_ver.status = ModelLifecycleStatus.ARCHIVED.value

    version.status = ModelLifecycleStatus.DEPLOYED.value
    deployment = Deployment(
        model_id=version.model_id,
        model_version_id=version.id,
        is_active=True,
        deployed_by=deployed_by,
        notes=notes,
    )
    db.add(deployment)
    db.commit()
    db.refresh(deployment)
    return deployment


def rollback_deployment(
    db: Session,
    deployment_id: int,
    deployed_by: int | None = None,
) -> Deployment:
    """Roll back production serving to the model version from a historical deployment."""
    target_dep = db.get(Deployment, deployment_id)
    if not target_dep:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Deployment {deployment_id} not found.",
        )
    dep = deploy_model_version(
        db=db,
        model_version_id=target_dep.model_version_id,
        deployed_by=deployed_by,
        notes=f"Rollback to deployment #{deployment_id}",
    )
    create_alert(
        db=db,
        severity="WARNING",
        category="DEPLOYMENT",
        alert_type="ROLLBACK_EXECUTED",
        title=f"Manual Rollback Executed (Deployment #{deployment_id})",
        message=f"Restored model version #{target_dep.model_version_id} as active deployment #{dep.id}.",
        model_id=dep.model_id,
        model_version_id=dep.model_version_id,
    )
    return dep


def get_active_deployment(db: Session, model_id: int | None = None) -> Deployment:
    """Fetch the currently active Deployment (optionally scoped to model_id)."""
    stmt = select(Deployment).where(Deployment.is_active.is_(True))
    if model_id is not None:
        stmt = stmt.where(Deployment.model_id == model_id)
    stmt = stmt.order_by(Deployment.deployed_at.desc())
    deployment = db.scalar(stmt)
    if not deployment:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No active deployed model found. Deploy a model version first.",
        )
    return deployment


def list_deployments(db: Session, active_only: bool = False) -> list[Deployment]:
    """List deployment audit records newest first."""
    stmt = select(Deployment).order_by(Deployment.deployed_at.desc())
    if active_only:
        stmt = stmt.where(Deployment.is_active.is_(True))
    return list(db.scalars(stmt))


def list_deployments_detailed(db: Session, active_only: bool = False) -> list[dict[str, Any]]:
    """Return deployments enriched with model metadata and Joblib expected input schema."""
    deployments = list_deployments(db, active_only=active_only)
    results: list[dict[str, Any]] = []
    for dep in deployments:
        version = db.get(ModelVersion, dep.model_version_id)
        ml_model = db.get(MLModel, dep.model_id)
        numeric_cols: list[str] = []
        categorical_cols: list[str] = []
        feature_cols: list[str] = version.feature_columns if version else []

        if version:
            try:
                bundle = get_loaded_bundle(version)
                numeric_cols = list(bundle.get("numeric_columns", []))
                categorical_cols = list(bundle.get("categorical_columns", []))
                feature_cols = list(bundle.get("feature_columns", feature_cols))
            except Exception:
                prep_info = version.preprocessing_info or {}
                numeric_cols = list(prep_info.get("numeric_columns", []))
                categorical_cols = list(prep_info.get("categorical_columns", []))

        results.append(
            {
                "id": dep.id,
                "model_id": dep.model_id,
                "model_name": ml_model.name if ml_model else f"Model #{dep.model_id}",
                "model_version_id": dep.model_version_id,
                "version_tag": version.version_tag if version else "-",
                "algorithm": version.algorithm if version else "-",
                "task_type": version.task_type if version else "-",
                "lifecycle_status": version.status if version else "-",
                "primary_metric_name": version.primary_metric_name if version else None,
                "primary_metric_value": version.primary_metric_value if version else None,
                "feature_columns": feature_cols,
                "numeric_columns": numeric_cols,
                "categorical_columns": categorical_cols,
                "target_column": version.target_column if version else None,
                "is_active": dep.is_active,
                "notes": dep.notes,
                "deployed_at": dep.deployed_at,
                "deactivated_at": dep.deactivated_at,
            }
        )
    return results
