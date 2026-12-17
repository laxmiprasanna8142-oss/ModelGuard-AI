from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any
from uuid import uuid4

from fastapi import HTTPException, UploadFile, status
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.lifecycle import ModelLifecycleStatus
from app.db.models import ModelVersion
from app.services.dataset_service import get_dataset_detail
from app.services.registry_service import get_next_version_number, get_or_create_ml_model
from app.services.training_service import extract_feature_importance
from app.utils.storage import (
    ArtifactSecurityError,
    safe_load_joblib_bundle,
    save_joblib_bundle,
)


def _parse_feature_list(raw: str | None) -> list[str]:
    if not raw or not raw.strip():
        return []
    text_val = raw.strip()
    if text_val.startswith("["):
        try:
            parsed = json.loads(text_val)
            if isinstance(parsed, list):
                return [str(x).strip() for x in parsed if str(x).strip()]
        except json.JSONDecodeError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid JSON list for features: {exc}",
            ) from exc
    return [item.strip() for item in text_val.split(",") if item.strip()]


def _parse_optional_json_dict(raw: str | None, field_name: str) -> dict[str, Any]:
    if not raw or not raw.strip():
        return {}
    try:
        parsed = json.loads(raw.strip())
    except json.JSONDecodeError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid JSON in '{field_name}': {exc}",
        ) from exc
    if not isinstance(parsed, dict):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"'{field_name}' must be a JSON object.",
        )
    return parsed


def _parse_sample_input(raw: str | None, expected_features: list[str]) -> dict[str, Any]:
    if not raw or not raw.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="A valid sample_input JSON object is required to verify live predictions on the imported model.",
        )
    try:
        parsed = json.loads(raw.strip())
    except json.JSONDecodeError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid JSON in 'sample_input_json': {exc}",
        ) from exc

    if isinstance(parsed, list) and parsed and isinstance(parsed[0], dict):
        parsed = parsed[0]
    if not isinstance(parsed, dict):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="sample_input_json must be a JSON object mapping feature names to sample values.",
        )

    missing = [col for col in expected_features if col not in parsed]
    if missing:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Sample input is missing expected feature(s): {missing}",
        )
    return parsed


def _extract_pipeline_and_metadata(loaded_obj: Any) -> tuple[Pipeline, dict[str, Any]]:
    if isinstance(loaded_obj, Pipeline):
        return loaded_obj, {}
    if isinstance(loaded_obj, dict) and isinstance(loaded_obj.get("pipeline"), Pipeline):
        return loaded_obj["pipeline"], loaded_obj
    raise HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST,
        detail=(
            "Uploaded Joblib artifact must be a fitted Scikit-learn Pipeline or a trusted dict bundle "
            "containing a 'pipeline' entry."
        ),
    )


def _verify_preprocessing_pipeline(pipeline: Pipeline) -> dict[str, Any]:
    steps = getattr(pipeline, "steps", [])
    if len(steps) < 2:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                "Imported artifact must include an explicit preprocessing transformer step before the estimator "
                "(Pipeline must contain at least 2 steps)."
            ),
        )
    prep_steps = steps[:-1]
    for step_name, step_obj in prep_steps:
        if not hasattr(step_obj, "transform"):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Preprocessing step '{step_name}' does not implement transform().",
            )
    try:
        check_is_fitted(pipeline)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Imported pipeline is not fitted: {exc}",
        ) from exc

    estimator = steps[-1][1]
    return {
        "has_preprocessing_pipeline": True,
        "pipeline_steps": [name for name, _ in steps],
        "estimator_class": estimator.__class__.__name__,
    }


def _infer_column_types(
    expected_features: list[str],
    numeric_features: list[str],
    categorical_features: list[str],
    sample_row: dict[str, Any],
    bundle_meta: dict[str, Any],
) -> tuple[list[str], list[str]]:
    if numeric_features or categorical_features:
        num = [c for c in expected_features if c in set(numeric_features)]
        cat = [c for c in expected_features if c in set(categorical_features)]
        for c in expected_features:
            if c not in num and c not in cat:
                val = sample_row.get(c)
                if isinstance(val, (int, float)) and not isinstance(val, bool):
                    num.append(c)
                else:
                    cat.append(c)
        return num, cat

    if bundle_meta.get("numeric_columns") or bundle_meta.get("categorical_columns"):
        b_num = set(bundle_meta.get("numeric_columns", []))
        b_cat = set(bundle_meta.get("categorical_columns", []))
        num = [c for c in expected_features if c in b_num]
        cat = [c for c in expected_features if c in b_cat]
        for c in expected_features:
            if c not in num and c not in cat:
                val = sample_row.get(c)
                if isinstance(val, (int, float)) and not isinstance(val, bool):
                    num.append(c)
                else:
                    cat.append(c)
        return num, cat

    num = []
    cat = []
    for c in expected_features:
        val = sample_row.get(c)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            num.append(c)
        else:
            cat.append(c)
    return num, cat


def _resolve_primary_metric(
    provided_metrics: dict[str, Any],
    task_type: str,
) -> tuple[str, float | None]:
    if not provided_metrics:
        return "not_provided", None

    preferred_keys = (
        ("f1_score", "accuracy", "roc_auc", "precision", "recall")
        if task_type == "classification"
        else ("r2_score", "rmse", "mae", "mse")
    )
    for key in preferred_keys:
        if key in provided_metrics and isinstance(provided_metrics[key], (int, float)):
            return key, float(provided_metrics[key])

    for key, val in provided_metrics.items():
        if isinstance(val, (int, float)):
            return str(key), float(val)
    return "not_provided", None


def import_existing_model(
    db: Session,
    file: UploadFile,
    model_name: str,
    algorithm: str,
    task_type: str,
    expected_features_raw: str,
    sample_input_raw: str,
    description: str | None = None,
    numeric_features_raw: str | None = None,
    categorical_features_raw: str | None = None,
    target_column: str | None = None,
    dataset_id: int | None = None,
    dataset_name: str | None = None,
    metrics_json: str | None = None,
    model_version_label: str | None = None,
    framework_version: str | None = None,
    dependency_versions_json: str | None = None,
    expected_checksum: str | None = None,
    created_by: int | None = None,
) -> ModelVersion:
    """Validate provenance, checksum, security, schema, and predictions before registering an imported model."""
    resolved_task = (task_type or "").strip().lower()
    if resolved_task not in ("classification", "regression"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="task_type must be 'classification' or 'regression'.",
        )

    filename = file.filename or "imported_model"
    lower_name = filename.lower()
    if lower_name.endswith(".onnx"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="ONNX import is planned as a future extension. Currently supported: trusted Scikit-learn .joblib pipelines.",
        )
    if not lower_name.endswith(".joblib"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unsupported model artifact extension. Only trusted Scikit-learn .joblib bundles are allowed.",
        )

    content = file.file.read()
    if not content:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded model file is empty.",
        )
    max_bytes = settings.max_upload_size_mb * 1024 * 1024
    if len(content) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Model artifact exceeds maximum upload size of {settings.max_upload_size_mb} MB.",
        )

    expected_features = _parse_feature_list(expected_features_raw)
    if not expected_features:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="expected_features must list at least one input feature name.",
        )

    numeric_features = _parse_feature_list(numeric_features_raw)
    categorical_features = _parse_feature_list(categorical_features_raw)
    sample_row = _parse_sample_input(sample_input_raw, expected_features)
    provided_metrics = _parse_optional_json_dict(metrics_json, "metrics_json")
    declared_deps = _parse_optional_json_dict(dependency_versions_json, "dependency_versions_json")

    linked_dataset = get_dataset_detail(db, dataset_id) if dataset_id is not None else None

    models_dir = Path(settings.storage_dir) / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    quarantine_path = models_dir / f"quarantine_{uuid4().hex[:10]}.joblib"
    quarantine_path.write_bytes(content)

    try:
        try:
            loaded_obj, uploaded_sha256 = safe_load_joblib_bundle(
                quarantine_path, expected_checksum=expected_checksum
            )
        except ArtifactSecurityError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

        pipeline, bundle_meta = _extract_pipeline_and_metadata(loaded_obj)
        prep_validation = _verify_preprocessing_pipeline(pipeline)

        # Verify framework compatibility
        runtime_sklearn = sklearn.__version__
        declared_sklearn = framework_version or declared_deps.get("scikit-learn") or bundle_meta.get("framework_version")
        compat_warnings: list[str] = []
        if declared_sklearn:
            dec_mm = ".".join(str(declared_sklearn).split(".")[:2])
            run_mm = ".".join(runtime_sklearn.split(".")[:2])
            if dec_mm != run_mm:
                compat_warnings.append(
                    f"Declared scikit-learn {declared_sklearn} differs from runtime {runtime_sklearn}; verify predictions carefully."
                )

        # Check pipeline expected feature names if estimator recorded them
        in_names = getattr(pipeline, "feature_names_in_", None)
        if in_names is not None:
            model_features = [str(c) for c in in_names]
            missing_in_schema = [c for c in model_features if c not in expected_features]
            if missing_in_schema:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Declared expected_features missing pipeline-required feature(s): {missing_in_schema}",
                )

        # Run real smoke-test prediction
        sample_df = pd.DataFrame([sample_row], columns=expected_features)
        try:
            test_preds = pipeline.predict(sample_df)
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Test prediction failed on imported pipeline with provided sample inputs: {exc}",
            ) from exc

        if len(test_preds) != 1 or pd.isna(test_preds[0]):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Imported pipeline test prediction returned empty or NaN output.",
            )

        pred_scalar = test_preds[0].item() if hasattr(test_preds[0], "item") else test_preds[0]
        if resolved_task == "regression":
            try:
                num_out = float(pred_scalar)
            except (TypeError, ValueError) as exc:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Regression model output must be numeric, got {pred_scalar!r}.",
                ) from exc
            if math.isnan(num_out) or math.isinf(num_out):
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Regression test prediction produced NaN or Inf.",
                )

        test_proba_dict = None
        if hasattr(pipeline, "predict_proba"):
            try:
                proba = pipeline.predict_proba(sample_df)
                classes = [c.item() if hasattr(c, "item") else c for c in getattr(pipeline, "classes_", [])]
                if len(classes) == proba.shape[1]:
                    test_proba_dict = {str(cls): round(float(proba[0][i]), 6) for i, cls in enumerate(classes)}
            except Exception:
                test_proba_dict = None

        num_cols, cat_cols = _infer_column_types(
            expected_features=expected_features,
            numeric_features=numeric_features,
            categorical_features=categorical_features,
            sample_row=sample_row,
            bundle_meta=bundle_meta,
        )
        primary_metric_name, primary_metric_value = _resolve_primary_metric(
            provided_metrics, resolved_task
        )

        # Build canonical feature importance if possible without mutating imported pipeline
        feat_imp: list[dict[str, Any]] = []
        try:
            prep_step = pipeline.named_steps.get("preprocessor") or pipeline[:-1]
            est_step = pipeline.named_steps.get("model") or pipeline[-1]
            feat_imp = extract_feature_importance(
                Pipeline([("preprocessor", prep_step), ("model", est_step)])
            )
        except Exception:
            feat_imp = []

        ml_model = get_or_create_ml_model(
            db=db,
            name=model_name,
            dataset_id=linked_dataset.id if linked_dataset else None,
            task_type=resolved_task,
            created_by=created_by,
            origin="IMPORTED",
            description=description,
        )
        version_num = get_next_version_number(db, ml_model.id)
        version_tag = f"v{version_num}"
        now_iso = datetime.now(timezone.utc).isoformat()

        runtime_deps = {
            "scikit-learn": runtime_sklearn,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "joblib": joblib.__version__,
        }
        preprocessing_info = {
            "imported": True,
            "pipeline_steps": prep_validation["pipeline_steps"],
            "estimator_class": prep_validation["estimator_class"],
            "numeric_columns": num_cols,
            "categorical_columns": cat_cols,
        }
        import_metadata = {
            "description": description,
            "external_version_label": model_version_label or version_tag,
            "external_dataset_name": dataset_name or (linked_dataset.name if linked_dataset else None),
            "original_filename": Path(filename).name,
            "uploaded_sha256": uploaded_sha256,
            "expected_checksum_verified": bool(expected_checksum),
            "declared_dependencies": declared_deps,
            "runtime_dependencies": runtime_deps,
            "compatibility_warnings": compat_warnings,
            "metrics_provided": bool(provided_metrics),
            "validation_checks": {
                "safe_deserialization": True,
                "preprocessing_pipeline_verified": True,
                "schema_verified": True,
                "smoke_prediction_passed": True,
                "smoke_test_output": pred_scalar,
                "smoke_test_probabilities": test_proba_dict,
            },
            "imported_at": now_iso,
        }

        canonical_bundle = {
            "pipeline": pipeline,
            "model_id": ml_model.id,
            "model_name": ml_model.name,
            "origin": "IMPORTED",
            "algorithm": algorithm.strip() or prep_validation["estimator_class"],
            "framework": "scikit-learn",
            "framework_version": str(declared_sklearn or runtime_sklearn),
            "dependency_versions": runtime_deps,
            "dataset_id": linked_dataset.id if linked_dataset else None,
            "dataset_name": dataset_name or (linked_dataset.name if linked_dataset else None),
            "feature_columns": expected_features,
            "numeric_columns": num_cols,
            "categorical_columns": cat_cols,
            "target_column": target_column or (linked_dataset.target_column if linked_dataset else None),
            "task_type": resolved_task,
            "trained_at": now_iso,
            "metrics": provided_metrics,
            "version_number": version_num,
            "version_tag": version_tag,
            "preprocessing_info": preprocessing_info,
        }
        artifact_path = models_dir / f"imported_{ml_model.id}_{version_tag}_{uuid4().hex[:8]}.joblib"
        final_checksum = save_joblib_bundle(canonical_bundle, artifact_path)

        version = ModelVersion(
            model_id=ml_model.id,
            dataset_id=linked_dataset.id if linked_dataset else None,
            origin="IMPORTED",
            version_number=version_num,
            version_tag=version_tag,
            algorithm=algorithm.strip() or prep_validation["estimator_class"],
            task_type=resolved_task,
            framework="scikit-learn",
            framework_version=str(declared_sklearn or runtime_sklearn),
            dependency_versions=runtime_deps,
            import_metadata=import_metadata,
            hyperparameters={},
            metrics=provided_metrics,
            primary_metric_name=primary_metric_name,
            primary_metric_value=primary_metric_value,
            training_duration_ms=0.0,
            feature_columns=expected_features,
            target_column=target_column or (linked_dataset.target_column if linked_dataset else None),
            feature_importance=feat_imp,
            preprocessing_info=preprocessing_info,
            artifact_path=str(artifact_path),
            artifact_checksum=final_checksum,
            status=ModelLifecycleStatus.READY_FOR_DEPLOYMENT.value,
            trigger_source="imported",
        )
        db.add(version)
        db.commit()
        db.refresh(version)
        return version
    finally:
        quarantine_path.unlink(missing_ok=True)
