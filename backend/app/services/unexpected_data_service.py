from threading import RLock
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import ModelVersion, UnexpectedDataEvent
from app.services.dataset_service import get_dataset_detail, load_reference_dataframe


_OOD_LOCK = RLock()
_OOD_CACHE: dict[str, dict[str, Any]] = {}


def _build_reference_profiler(
    ref_df: pd.DataFrame,
    feature_columns: list[str],
    numeric_columns: list[str],
    categorical_columns: list[str],
) -> dict[str, Any]:
    """Fit IsolationForest OOD detector and reference bounds strictly from training/reference features."""
    present_cols = [c for c in feature_columns if c in ref_df.columns]
    X_ref = ref_df[present_cols].copy()
    num_cols = [c for c in numeric_columns if c in present_cols]
    cat_cols = [c for c in categorical_columns if c in present_cols]

    bounds: dict[str, dict[str, Any]] = {}
    for col in num_cols:
        vals = pd.to_numeric(X_ref[col], errors="coerce").dropna()
        if len(vals) > 0:
            bounds[col] = {
                "type": "numeric",
                "min": float(vals.min()),
                "max": float(vals.max()),
                "mean": float(vals.mean()),
                "std": float(vals.std(ddof=0) or 1.0),
            }
            X_ref[col] = pd.to_numeric(X_ref[col], errors="coerce")
    for col in cat_cols:
        cats = sorted({str(v) for v in X_ref[col].dropna().tolist()})
        bounds[col] = {"type": "categorical", "known_categories": cats}
        X_ref[col] = X_ref[col].astype(str)

    detector = None
    if len(X_ref) >= 15 and present_cols:
        transformers = []
        if num_cols:
            transformers.append(
                (
                    "num",
                    Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]),
                    num_cols,
                )
            )
        if cat_cols:
            transformers.append(
                (
                    "cat",
                    Pipeline(
                        [
                            ("imp", SimpleImputer(strategy="most_frequent")),
                            ("enc", OneHotEncoder(handle_unknown="ignore")),
                        ]
                    ),
                    cat_cols,
                )
            )
        if transformers:
            pre = ColumnTransformer(transformers=transformers, remainder="drop")
            iso = IsolationForest(
                n_estimators=100,
                contamination=0.05,
                random_state=42,
            )
            detector = Pipeline([("pre", pre), ("iso", iso)])
            detector.fit(X_ref)

    return {
        "feature_columns": present_cols,
        "numeric_columns": num_cols,
        "categorical_columns": cat_cols,
        "bounds": bounds,
        "detector": detector,
    }


def get_or_fit_reference_profiler(
    db: Session,
    version: ModelVersion,
    feature_columns: list[str],
    numeric_columns: list[str],
    categorical_columns: list[str],
) -> dict[str, Any] | None:
    """Return cached IsolationForest + reference range profile for a model version."""
    if version.dataset_id is None:
        return None

    cache_key = f"v{version.id}:ds{version.dataset_id}:{version.artifact_checksum}"
    with _OOD_LOCK:
        cached = _OOD_CACHE.get(cache_key)
        if cached is not None:
            return cached

        dataset = get_dataset_detail(db, version.dataset_id)
        ref_df = load_reference_dataframe(dataset)
        profile = _build_reference_profiler(
            ref_df=ref_df,
            feature_columns=feature_columns,
            numeric_columns=numeric_columns,
            categorical_columns=categorical_columns,
        )
        _OOD_CACHE[cache_key] = profile
        return profile


def inspect_records_for_anomalies(
    db: Session,
    version: ModelVersion,
    input_df: pd.DataFrame,
    feature_columns: list[str],
    numeric_columns: list[str],
    categorical_columns: list[str],
    probas: np.ndarray | None,
    low_conf_threshold: float = 0.60,
) -> list[dict[str, Any]]:
    """Evaluate schema range bounds, IsolationForest OOD status, and classification confidence per record."""
    profile = get_or_fit_reference_profiler(
        db=db,
        version=version,
        feature_columns=feature_columns,
        numeric_columns=numeric_columns,
        categorical_columns=categorical_columns,
    )

    iso_labels = None
    iso_scores = None
    if profile and profile.get("detector") is not None:
        try:
            detector = profile["detector"]
            cols = profile["feature_columns"]
            score_df = input_df[cols].copy()
            for c in profile["numeric_columns"]:
                score_df[c] = pd.to_numeric(score_df[c], errors="coerce")
            for c in profile["categorical_columns"]:
                score_df[c] = score_df[c].astype(str)
            iso_labels = detector.predict(score_df)
            iso_scores = detector.decision_function(score_df)
        except Exception:
            iso_labels = None
            iso_scores = None

    bounds = profile.get("bounds", {}) if profile else {}
    results: list[dict[str, Any]] = []

    for idx in range(len(input_df)):
        row = input_df.iloc[idx]
        conf: float | None = None
        if version.task_type == "classification" and probas is not None:
            try:
                conf = round(float(np.max(probas[idx])), 6)
            except Exception:
                conf = None

        out_of_range_feats: list[str] = []
        unseen_cat_feats: list[str] = []
        deviation_notes: list[str] = []

        for col, spec in bounds.items():
            val = row.get(col)
            if pd.isna(val):
                continue
            if spec["type"] == "numeric":
                num_v = float(val)
                if num_v < spec["min"] or num_v > spec["max"]:
                    out_of_range_feats.append(col)
                    z = abs(num_v - spec["mean"]) / max(spec["std"], 1e-6)
                    deviation_notes.append(
                        f"{col}={num_v:.3f} outside reference [{spec['min']:.2f}, {spec['max']:.2f}] (z={z:.1f})"
                    )
            elif spec["type"] == "categorical":
                s_val = str(val)
                if spec["known_categories"] and s_val not in spec["known_categories"]:
                    unseen_cat_feats.append(col)
                    deviation_notes.append(f"{col}='{s_val}' unseen in reference categories")

        is_ood = bool(iso_labels is not None and int(iso_labels[idx]) == -1)
        anom_score = (
            round(float(iso_scores[idx]), 6) if iso_scores is not None else None
        )
        low_conf = bool(
            version.task_type == "classification"
            and conf is not None
            and conf < low_conf_threshold
        )

        # Pick clear primary detection status
        if is_ood:
            det_status = "Out-of-Distribution"
        elif low_conf:
            det_status = "Low Prediction Confidence"
        elif out_of_range_feats or unseen_cat_feats:
            det_status = "Warning"
        else:
            det_status = "Normal"

        affected = sorted(set(out_of_range_feats + unseen_cat_feats))
        if is_ood and not affected and bounds:
            # Attribute top z-score features for Isolation Forest OOD explanation
            z_pairs = []
            for col, spec in bounds.items():
                if spec["type"] == "numeric" and not pd.isna(row.get(col)):
                    z = abs(float(row.get(col)) - spec["mean"]) / max(spec["std"], 1e-6)
                    z_pairs.append((col, z))
            z_pairs.sort(key=lambda t: t[1], reverse=True)
            affected = [col for col, z in z_pairs[:3] if z >= 1.5]
            if z_pairs:
                top_c, top_z = z_pairs[0]
                deviation_notes.append(f"IsolationForest outlier (top deviation: {top_c}, z={top_z:.1f})")

        results.append(
            {
                "prediction_confidence": conf,
                "anomaly_score": anom_score,
                "is_ood": is_ood,
                "detection_status": det_status,
                "affected_features": affected,
                "low_confidence": low_conf,
                "notes": deviation_notes,
            }
        )
    return results


def compute_statistical_drift_tests(
    ref_df: pd.DataFrame,
    cur_df: pd.DataFrame,
    columns: list[str],
    alpha: float = 0.05,
) -> dict[str, dict[str, Any]]:
    """Run Kolmogorov-Smirnov (numeric) and Chi-square (categorical) tests per feature."""
    results: dict[str, dict[str, Any]] = {}
    for col in columns:
        if pd.api.types.is_numeric_dtype(ref_df[col]):
            r_vals = pd.to_numeric(ref_df[col], errors="coerce").dropna().to_numpy(dtype=float)
            c_vals = pd.to_numeric(cur_df[col], errors="coerce").dropna().to_numpy(dtype=float)
            if len(r_vals) >= 2 and len(c_vals) >= 2:
                ks_res = stats.ks_2samp(r_vals, c_vals)
                p_val = round(float(ks_res.pvalue), 6)
                results[col] = {
                    "test": "ks_2samp",
                    "feature_type": "numeric",
                    "statistic": round(float(ks_res.statistic), 6),
                    "p_value": p_val,
                    "drifted": bool(p_val < alpha),
                }
        else:
            r_cat = ref_df[col].fillna("__MISSING__").astype(str)
            c_cat = cur_df[col].fillna("__MISSING__").astype(str)
            cats = sorted(set(r_cat.unique()).union(set(c_cat.unique())))
            if len(cats) >= 2 and len(r_cat) > 0 and len(c_cat) > 0:
                r_counts = [int((r_cat == c).sum()) for c in cats]
                c_counts = [int((c_cat == c).sum()) for c in cats]
                try:
                    chi2, p_val, _, _ = stats.chi2_contingency([r_counts, c_counts])
                    p_rounded = round(float(p_val), 6)
                    results[col] = {
                        "test": "chi_square",
                        "feature_type": "categorical",
                        "statistic": round(float(chi2), 6),
                        "p_value": p_rounded,
                        "drifted": bool(p_rounded < alpha),
                    }
                except Exception:
                    pass
    return results


def record_unexpected_event(
    db: Session,
    version: ModelVersion,
    event_status: str,
    severity: str,
    check_source: str,
    affected_features: list[str],
    explanation: str,
    details: dict[str, Any] | None = None,
    prediction_record_id: int | None = None,
    drift_report_id: int | None = None,
    commit: bool = False,
) -> UnexpectedDataEvent:
    """Persist an UnexpectedDataEvent classification linked to the affected model version."""
    ev = UnexpectedDataEvent(
        model_id=version.model_id,
        model_version_id=version.id,
        prediction_record_id=prediction_record_id,
        drift_report_id=drift_report_id,
        event_status=event_status,
        severity=severity,
        check_source=check_source,
        affected_features=affected_features,
        explanation=explanation,
        details=details or {},
    )
    db.add(ev)
    if commit:
        db.commit()
        db.refresh(ev)
    return ev


def list_unexpected_events(
    db: Session,
    model_version_id: int | None = None,
    event_status: str | None = None,
    limit: int = 100,
) -> list[UnexpectedDataEvent]:
    """List persisted UnexpectedDataEvents newest first."""
    stmt = select(UnexpectedDataEvent).order_by(UnexpectedDataEvent.created_at.desc()).limit(limit)
    if model_version_id is not None:
        stmt = stmt.where(UnexpectedDataEvent.model_version_id == model_version_id)
    if event_status:
        stmt = stmt.where(UnexpectedDataEvent.event_status == event_status)
    return list(db.scalars(stmt))
