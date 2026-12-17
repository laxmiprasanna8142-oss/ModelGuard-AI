from typing import Any

from fastapi import HTTPException, status
import numpy as np
import pandas as pd
import shap
from sqlalchemy.orm import Session

from app.db.models import ModelVersion, PredictionRecord
from app.services.dataset_service import get_dataset_detail, load_reference_dataframe
from app.services.deployment_service import get_loaded_bundle
from app.services.registry_service import get_model_version


def _get_background_dataframe(
    db: Session,
    version: ModelVersion,
    feature_columns: list[str],
    max_samples: int,
    fallback_row: dict[str, Any] | None = None,
) -> pd.DataFrame:
    if version.dataset_id is not None:
        dataset = get_dataset_detail(db, version.dataset_id)
        ref_df = load_reference_dataframe(dataset)
        bg = ref_df[feature_columns].copy()
        if len(bg) > max_samples:
            bg = bg.sample(n=max_samples, random_state=42)
        return bg

    from sqlalchemy import select

    preds = list(
        db.scalars(
            select(PredictionRecord)
            .where(PredictionRecord.model_version_id == version.id)
            .order_by(PredictionRecord.created_at.desc())
            .limit(max_samples)
        )
    )
    if preds:
        rows = [{col: p.input_features.get(col) for col in feature_columns} for p in preds]
        return pd.DataFrame(rows, columns=feature_columns)
    if fallback_row is not None:
        return pd.DataFrame([{col: fallback_row.get(col) for col in feature_columns}], columns=feature_columns)
    raise HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST,
        detail="No reference dataset or logged predictions available to compute background SHAP baseline.",
    )


def _strip_prefix(name: str) -> str:
    if "__" in name:
        return name.split("__", 1)[1]
    return name


def _map_to_source_column(transformed_name: str, feature_columns: list[str]) -> str:
    clean = _strip_prefix(transformed_name)
    if clean in feature_columns:
        return clean
    # OneHotEncoder produces "<col>_<category>"; match longest column prefix
    candidates = [col for col in feature_columns if clean.startswith(f"{col}_")]
    if candidates:
        return max(candidates, key=len)
    return clean


def _normalize_shap_matrix(raw_values: Any, n_samples: int, n_features: int) -> np.ndarray:
    """Normalize SHAP return values across Tree/Linear/binary/multiclass explainers into (n_samples, n_features)."""
    if isinstance(raw_values, list):
        arrs = [np.asarray(a, dtype=float) for a in raw_values]
        if len(arrs) == 2:
            return arrs[1].reshape(n_samples, n_features)
        stacked = np.stack([np.abs(a) for a in arrs], axis=0)
        return np.mean(stacked, axis=0).reshape(n_samples, n_features)

    arr = np.asarray(raw_values, dtype=float)
    if arr.ndim == 3:
        # (n_samples, n_features, n_classes)
        if arr.shape[2] == 2:
            return arr[:, :, 1]
        return np.mean(np.abs(arr), axis=2)
    if arr.ndim == 1:
        return arr.reshape(1, -1)
    return arr.reshape(n_samples, n_features)


def _normalize_base_value(expected_value: Any) -> float:
    if isinstance(expected_value, (list, tuple, np.ndarray)):
        flat = np.asarray(expected_value, dtype=float).ravel()
        if len(flat) == 2:
            return float(flat[1])
        return float(flat[0]) if len(flat) > 0 else 0.0
    try:
        return float(expected_value)
    except (TypeError, ValueError):
        return 0.0


def _build_explainer(estimator: Any, background_matrix: np.ndarray, algo_name: str) -> tuple[Any, str]:
    """Select the exact SHAP explainer matching the Scikit-learn estimator."""
    if any(k in algo_name for k in ("RandomForest", "GradientBoosting")):
        try:
            return shap.TreeExplainer(estimator), "TreeExplainer"
        except Exception:
            pass
    if "Linear" in algo_name or "Logistic" in algo_name:
        try:
            return shap.LinearExplainer(estimator, background_matrix), "LinearExplainer"
        except Exception:
            pass
    return shap.Explainer(estimator.predict, background_matrix), "PermutationExplainer"


def compute_global_shap(
    db: Session,
    version_id: int,
    max_samples: int = 60,
) -> dict[str, Any]:
    """Compute global mean |SHAP| feature attributions for a trained or imported model version."""
    version = get_model_version(db, version_id)
    bundle = get_loaded_bundle(version)
    pipeline = bundle["pipeline"]
    feature_columns: list[str] = list(bundle["feature_columns"])

    X_ref = _get_background_dataframe(db, version, feature_columns, max_samples)

    preprocessor = pipeline.named_steps.get("preprocessor") or pipeline[:-1]
    estimator = pipeline.named_steps.get("model") or pipeline[-1]

    X_transformed = preprocessor.transform(X_ref)
    if hasattr(X_transformed, "toarray"):
        X_transformed = X_transformed.toarray()
    X_arr = np.asarray(X_transformed, dtype=float)

    try:
        transformed_names = list(preprocessor.get_feature_names_out())
    except Exception:
        transformed_names = [f"f_{i}" for i in range(X_arr.shape[1])]

    explainer, explainer_name = _build_explainer(estimator, X_arr, version.algorithm)
    raw_shap = explainer.shap_values(X_arr)
    if hasattr(raw_shap, "values"):
        raw_shap = raw_shap.values
    shap_mat = _normalize_shap_matrix(raw_shap, X_arr.shape[0], X_arr.shape[1])

    mean_abs = np.mean(np.abs(shap_mat), axis=0)
    col_totals: dict[str, float] = {col: 0.0 for col in feature_columns}
    for idx, tname in enumerate(transformed_names):
        src = _map_to_source_column(str(tname), feature_columns)
        col_totals[src] = col_totals.get(src, 0.0) + float(mean_abs[idx])

    total_sum = sum(col_totals.values()) or 1.0
    summary = sorted(
        [
            {
                "feature": feat,
                "mean_abs_shap": round(val, 6),
                "normalized_pct": round((val / total_sum) * 100.0, 2),
            }
            for feat, val in col_totals.items()
        ],
        key=lambda item: item["mean_abs_shap"],
        reverse=True,
    )

    return {
        "model_version_id": version.id,
        "version_tag": version.version_tag,
        "algorithm": version.algorithm,
        "explainer": explainer_name,
        "sample_count": int(len(X_ref)),
        "base_value": round(_normalize_base_value(getattr(explainer, "expected_value", 0.0)), 6),
        "global_shap": summary,
    }


def compute_local_shap(
    db: Session,
    record_id: int,
) -> dict[str, Any]:
    """Compute per-feature SHAP contributions explaining a single logged prediction."""
    record = db.get(PredictionRecord, record_id)
    if not record:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Prediction record {record_id} not found.",
        )

    version = get_model_version(db, record.model_version_id)
    bundle = get_loaded_bundle(version)
    pipeline = bundle["pipeline"]
    feature_columns: list[str] = list(bundle["feature_columns"])

    bg_df = _get_background_dataframe(
        db, version, feature_columns, 40, fallback_row=record.input_features
    )

    row_df = pd.DataFrame([{col: record.input_features.get(col) for col in feature_columns}])
    preprocessor = pipeline.named_steps.get("preprocessor") or pipeline[:-1]
    estimator = pipeline.named_steps.get("model") or pipeline[-1]

    bg_trans = preprocessor.transform(bg_df)
    row_trans = preprocessor.transform(row_df)
    if hasattr(bg_trans, "toarray"):
        bg_trans = bg_trans.toarray()
    if hasattr(row_trans, "toarray"):
        row_trans = row_trans.toarray()
    bg_arr = np.asarray(bg_trans, dtype=float)
    row_arr = np.asarray(row_trans, dtype=float)

    try:
        transformed_names = list(preprocessor.get_feature_names_out())
    except Exception:
        transformed_names = [f"f_{i}" for i in range(row_arr.shape[1])]

    explainer, explainer_name = _build_explainer(estimator, bg_arr, version.algorithm)
    raw_shap = explainer.shap_values(row_arr)
    if hasattr(raw_shap, "values"):
        raw_shap = raw_shap.values
    shap_vec = _normalize_shap_matrix(raw_shap, 1, row_arr.shape[1])[0]

    col_contribs: dict[str, float] = {col: 0.0 for col in feature_columns}
    for idx, tname in enumerate(transformed_names):
        src = _map_to_source_column(str(tname), feature_columns)
        col_contribs[src] = col_contribs.get(src, 0.0) + float(shap_vec[idx])

    contributions = sorted(
        [
            {
                "feature": feat,
                "feature_value": record.input_features.get(feat),
                "shap_value": round(val, 6),
                "direction": "increases" if val >= 0 else "decreases",
            }
            for feat, val in col_contribs.items()
        ],
        key=lambda item: abs(item["shap_value"]),
        reverse=True,
    )

    return {
        "prediction_id": record.id,
        "model_version_id": version.id,
        "version_tag": version.version_tag,
        "algorithm": version.algorithm,
        "predicted_value": record.predicted_value,
        "explainer": explainer_name,
        "base_value": round(_normalize_base_value(getattr(explainer, "expected_value", 0.0)), 6),
        "contributions": contributions,
    }
