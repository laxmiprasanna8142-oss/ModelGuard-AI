from datetime import datetime, timezone
from pathlib import Path
import time
from typing import Any, Callable
from uuid import uuid4

from fastapi import HTTPException, status
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import KFold, RandomizedSearchCV, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.lifecycle import ModelLifecycleStatus
from app.db.models import Dataset, ModelVersion, TrainingJob
from app.db.session import SessionLocal
from app.services.dataset_service import (
    get_dataset_detail,
    load_raw_dataframe,
    load_reference_dataframe,
    preprocess_dataset,
    select_dataset_target,
)
from app.services.evaluation_service import evaluate_predictions
from app.services.preprocessing_service import build_preprocessor, split_features_and_target
from app.services.registry_service import get_next_version_number, get_or_create_ml_model
from app.utils.storage import save_joblib_bundle


ESTIMATOR_REGISTRY: dict[str, dict[str, Any]] = {
    "classification": {
        "LogisticRegression": (
            LogisticRegression,
            {"max_iter": 1000, "random_state": 42},
        ),
        "RandomForestClassifier": (
            RandomForestClassifier,
            {"n_estimators": 120, "random_state": 42},
        ),
        "GradientBoostingClassifier": (
            GradientBoostingClassifier,
            {"n_estimators": 100, "random_state": 42},
        ),
    },
    "regression": {
        "LinearRegression": (LinearRegression, {}),
        "RandomForestRegressor": (
            RandomForestRegressor,
            {"n_estimators": 120, "random_state": 42},
        ),
        "GradientBoostingRegressor": (
            GradientBoostingRegressor,
            {"n_estimators": 100, "random_state": 42},
        ),
    },
}


def get_supported_algorithms(task_type: str) -> list[dict[str, Any]]:
    """Return supported Scikit-learn algorithms and default hyperparameters for a task type."""
    task_map = ESTIMATOR_REGISTRY.get(task_type)
    if not task_map:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported task_type '{task_type}'. Expected 'classification' or 'regression'.",
        )
    return [
        {"algorithm": name, "default_hyperparameters": defaults}
        for name, (_, defaults) in task_map.items()
    ]


def build_estimator(task_type: str, algorithm: str, hyperparameters: dict[str, Any]) -> Any:
    """Instantiate a supported Scikit-learn estimator for the requested task type."""
    task_map = ESTIMATOR_REGISTRY.get(task_type)
    if not task_map or algorithm not in task_map:
        supported = list(ESTIMATOR_REGISTRY.get(task_type, {}).keys())
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported algorithm '{algorithm}' for {task_type}. Supported: {supported}",
        )
    estimator_cls, default_params = task_map[algorithm]
    merged_params = {**default_params, **hyperparameters}
    try:
        return estimator_cls(**merged_params)
    except TypeError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid hyperparameters for {algorithm}: {exc}",
        ) from exc


def extract_feature_importance(pipeline: Pipeline) -> list[dict[str, Any]]:
    """Extract sorted feature importances or linear coefficients from a fitted pipeline."""
    preprocessor = pipeline.named_steps.get("preprocessor")
    estimator = pipeline.named_steps.get("model")
    if preprocessor is None or estimator is None:
        return []

    try:
        raw_names = list(preprocessor.get_feature_names_out())
    except Exception:
        return []

    clean_names = [
        name.split("__", 1)[1] if "__" in name else str(name)
        for name in raw_names
    ]

    if hasattr(estimator, "feature_importances_"):
        weights = np.asarray(estimator.feature_importances_, dtype=float)
    elif hasattr(estimator, "coef_"):
        coef = np.asarray(estimator.coef_, dtype=float)
        weights = np.mean(np.abs(coef), axis=0) if coef.ndim == 2 else np.abs(coef)
    else:
        return []

    total = float(np.sum(weights))
    pairs = [
        {
            "feature": clean_names[idx],
            "importance": round(float(val / total) if total > 0 else float(val), 6),
        }
        for idx, val in enumerate(weights[: len(clean_names)])
    ]
    pairs.sort(key=lambda item: item["importance"], reverse=True)
    return pairs[:25]


def _resolve_splits(
    dataset: Dataset,
    df: pd.DataFrame,
    task_type: str,
    test_size: float,
    trigger_source: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.DataFrame | None, pd.Series | None]:
    """Load preprocessed train/val/test splits when present, or split dynamically."""
    if (
        dataset.preprocessing_status == "PREPROCESSED"
        and dataset.train_path
        and dataset.val_path
        and Path(dataset.train_path).exists()
        and Path(dataset.val_path).exists()
        and trigger_source in ("manual", "quick_automl", "advanced", "comparison")
    ):
        train_df = pd.read_csv(dataset.train_path)
        val_df = pd.read_csv(dataset.val_path)
        X_train = train_df.drop(columns=[dataset.target_column])
        y_train = train_df[dataset.target_column]
        X_val = val_df.drop(columns=[dataset.target_column])
        y_val = val_df[dataset.target_column]
        X_test = None
        y_test = None
        if dataset.test_path and Path(dataset.test_path).exists():
            test_df = pd.read_csv(dataset.test_path)
            X_test = test_df.drop(columns=[dataset.target_column])
            y_test = test_df[dataset.target_column]
        return X_train, X_val, y_train, y_val, X_test, y_test

    prep_cfg = dataset.preprocessing_config or {}
    X_train, X_val, y_train, y_val = split_features_and_target(
        df=df,
        target_column=dataset.target_column,
        task_type=task_type,
        test_size=test_size,
        time_column=prep_cfg.get("time_column"),
    )
    return X_train, X_val, y_train, y_val, None, None


class _TrainingCancelledError(Exception):
    """Internal control exception raised cleanly when a job cancellation is requested."""


def _param_distributions(algorithm: str) -> dict[str, list[Any]]:
    if algorithm == "LogisticRegression":
        return {"model__C": [0.1, 0.5, 1.0, 5.0, 10.0]}
    if algorithm in ("RandomForestClassifier", "RandomForestRegressor"):
        return {
            "model__n_estimators": [60, 100, 140],
            "model__max_depth": [None, 6, 12],
            "model__min_samples_split": [2, 5],
        }
    if algorithm in ("GradientBoostingClassifier", "GradientBoostingRegressor"):
        return {
            "model__n_estimators": [60, 100, 140],
            "model__learning_rate": [0.05, 0.1, 0.2],
            "model__max_depth": [2, 3, 4],
        }
    return {}


def _resolve_cv_splitter(task_type: str, y_train: pd.Series, cv_folds: int) -> Any | None:
    if cv_folds < 2 or len(y_train) < 10:
        return None
    if task_type == "classification":
        min_cls = int(y_train.value_counts().min()) if y_train.nunique() >= 2 else 0
        eff = min(cv_folds, min_cls)
        if eff < 2:
            return None
        return StratifiedKFold(n_splits=eff, shuffle=True, random_state=42)
    eff = min(cv_folds, len(y_train))
    return KFold(n_splits=eff, shuffle=True, random_state=42) if eff >= 2 else None


def train_and_register_version(
    db: Session,
    dataset: Dataset,
    df: pd.DataFrame,
    model_name: str,
    task_type: str,
    algorithm: str,
    hyperparameters: dict[str, Any],
    test_size: float = 0.2,
    parent_version_id: int | None = None,
    trigger_source: str = "manual",
    created_by: int | None = None,
    stage_callback: Callable[[str, str], None] | None = None,
    cv_folds: int = 0,
    tuning_mode: str = "default",
    resolved_splits: tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.DataFrame | None, pd.Series | None] | None = None,
) -> ModelVersion:
    """Fit a Scikit-learn preprocessing + estimator pipeline, evaluate it, and register a version."""
    if not dataset.target_column:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Dataset does not have a validated target_column selected.",
        )

    def _emit(stage: str, msg: str) -> None:
        if stage_callback:
            stage_callback(stage, msg)

    prep_cfg = dataset.preprocessing_config or {}
    if resolved_splits is not None:
        X_train, X_val, y_train, y_val, X_test, y_test = resolved_splits
    else:
        _emit("PREPARING_SPLITS", f"Resolving leakage-free train/validation splits on dataset '{dataset.name}'.")
        X_train, X_val, y_train, y_val, X_test, y_test = _resolve_splits(
            dataset=dataset,
            df=df,
            task_type=task_type,
            test_size=test_size,
            trigger_source=trigger_source,
        )

    preprocessor, numeric_cols, categorical_cols = build_preprocessor(
        X_train,
        missing_numeric_strategy=prep_cfg.get("missing_numeric_strategy", "median"),
        missing_categorical_strategy=prep_cfg.get("missing_categorical_strategy", "most_frequent"),
        scaling_strategy=prep_cfg.get("scaling_strategy", "standard"),
        encoding_strategy=prep_cfg.get("encoding_strategy", "onehot"),
        outlier_strategy=prep_cfg.get("outlier_strategy", "none"),
    )
    estimator = build_estimator(task_type, algorithm, hyperparameters)
    pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("model", estimator)])

    _emit("FITTING_PIPELINE", f"Fitting {algorithm} pipeline on {len(X_train)} training rows ({len(X_train.columns)} features).")
    start = time.perf_counter()

    effective_hyperparams = dict(hyperparameters)
    cv_meta: dict[str, Any] = {}
    cv_splitter = _resolve_cv_splitter(task_type, y_train, cv_folds)
    scoring = "f1_weighted" if task_type == "classification" else "r2"

    param_dist = _param_distributions(algorithm) if tuning_mode == "randomized" else {}
    if tuning_mode == "randomized" and param_dist and cv_splitter is not None:
        search = RandomizedSearchCV(
            estimator=pipeline,
            param_distributions=param_dist,
            n_iter=min(5, sum(len(v) for v in param_dist.values())),
            cv=cv_splitter,
            scoring=scoring,
            n_jobs=1,
            random_state=42,
        )
        search.fit(X_train, y_train)
        pipeline = search.best_estimator_
        tuned = {k.replace("model__", ""): v for k, v in (search.best_params_ or {}).items()}
        effective_hyperparams.update(tuned)
        cv_meta = {
            "cv_score_mean": round(float(search.best_score_), 6),
            "cv_folds": int(getattr(cv_splitter, "n_splits", cv_folds)),
            "tuning_mode": "randomized",
        }
    else:
        pipeline.fit(X_train, y_train)
        if cv_splitter is not None:
            try:
                cv_scores = cross_val_score(pipeline, X_train, y_train, cv=cv_splitter, scoring=scoring, n_jobs=1)
                cv_meta = {
                    "cv_score_mean": round(float(np.mean(cv_scores)), 6),
                    "cv_score_std": round(float(np.std(cv_scores)), 6),
                    "cv_folds": int(getattr(cv_splitter, "n_splits", cv_folds)),
                    "tuning_mode": tuning_mode,
                }
            except Exception:
                pass

    training_duration_ms = round((time.perf_counter() - start) * 1000.0, 3)

    _emit("EVALUATING_VALIDATION", f"Evaluating {algorithm} on {len(X_val)} validation rows.")
    # Evaluate strictly on validation split for model selection
    y_val_pred = pipeline.predict(X_val)
    y_val_proba = pipeline.predict_proba(X_val) if hasattr(pipeline, "predict_proba") else None
    val_metrics, primary_name, primary_value = evaluate_predictions(
        y_true=y_val,
        y_pred=y_val_pred,
        task_type=task_type,
        y_proba=y_val_proba,
    )

    # Compute training metric for overfitting visibility (never used for selection)
    y_train_pred = pipeline.predict(X_train)
    _, _, train_primary_value = evaluate_predictions(
        y_true=y_train,
        y_pred=y_train_pred,
        task_type=task_type,
    )
    val_metrics["train_primary_metric"] = train_primary_value
    if cv_meta:
        val_metrics.update(cv_meta)

    if X_test is not None and y_test is not None and len(X_test) > 0:
        y_test_pred = pipeline.predict(X_test)
        y_test_proba = pipeline.predict_proba(X_test) if hasattr(pipeline, "predict_proba") else None
        test_metrics, _, _ = evaluate_predictions(
            y_true=y_test,
            y_pred=y_test_pred,
            task_type=task_type,
            y_proba=y_test_proba,
        )
        val_metrics["test_metrics"] = test_metrics

    feature_importance = extract_feature_importance(pipeline)
    feature_columns = list(X_train.columns)
    preprocessing_info = {
        "numeric_columns": numeric_cols,
        "categorical_columns": categorical_cols,
        "missing_numeric_strategy": prep_cfg.get("missing_numeric_strategy", "median"),
        "missing_categorical_strategy": prep_cfg.get("missing_categorical_strategy", "most_frequent"),
        "scaling_strategy": prep_cfg.get("scaling_strategy", "standard"),
        "encoding_strategy": prep_cfg.get("encoding_strategy", "onehot"),
        "outlier_strategy": prep_cfg.get("outlier_strategy", "none"),
    }

    resolved_ds_id = dataset.id if getattr(dataset, "id", None) and dataset.id > 0 else None
    ml_model = get_or_create_ml_model(
        db=db,
        name=model_name,
        dataset_id=resolved_ds_id,
        task_type=task_type,
        created_by=created_by,
        origin="TRAINED",
    )
    version_num = get_next_version_number(db, ml_model.id)
    version_tag = f"v{version_num}"
    trained_at = datetime.now(timezone.utc)
    dep_versions = {
        "scikit-learn": sklearn.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "joblib": joblib.__version__,
    }

    _emit("SAVING_ARTIFACT", f"Serializing unified preprocessing + estimator Joblib bundle for {version_tag}.")
    bundle = {
        "pipeline": pipeline,
        "model_id": ml_model.id,
        "model_name": ml_model.name,
        "origin": "TRAINED",
        "algorithm": algorithm,
        "framework": "scikit-learn",
        "framework_version": sklearn.__version__,
        "dependency_versions": dep_versions,
        "dataset_id": resolved_ds_id,
        "dataset_name": dataset.name,
        "feature_columns": feature_columns,
        "numeric_columns": numeric_cols,
        "categorical_columns": categorical_cols,
        "target_column": dataset.target_column,
        "task_type": task_type,
        "trained_at": trained_at.isoformat(),
        "metrics": val_metrics,
        "version_number": version_num,
        "version_tag": version_tag,
        "preprocessing_info": preprocessing_info,
    }
    models_dir = Path(settings.storage_dir) / "models"
    artifact_path = models_dir / f"model_{ml_model.id}_{version_tag}_{uuid4().hex[:8]}.joblib"
    checksum = save_joblib_bundle(bundle, artifact_path)

    version = ModelVersion(
        model_id=ml_model.id,
        dataset_id=resolved_ds_id,
        origin="TRAINED",
        version_number=version_num,
        version_tag=version_tag,
        algorithm=algorithm,
        task_type=task_type,
        framework="scikit-learn",
        framework_version=sklearn.__version__,
        dependency_versions=dep_versions,
        hyperparameters=effective_hyperparams,
        metrics=val_metrics,
        primary_metric_name=primary_name,
        primary_metric_value=primary_value,
        training_duration_ms=training_duration_ms,
        feature_columns=feature_columns,
        target_column=dataset.target_column,
        feature_importance=feature_importance,
        preprocessing_info=preprocessing_info,
        artifact_path=str(artifact_path),
        artifact_checksum=checksum,
        status=ModelLifecycleStatus.READY_FOR_DEPLOYMENT.value,
        parent_version_id=parent_version_id,
        trigger_source=trigger_source,
    )
    db.add(version)
    db.commit()
    db.refresh(version)
    return version


def compare_and_train_models(
    db: Session,
    dataset_id: int,
    model_name: str,
    task_type: str | None = None,
    algorithms: list[str] | None = None,
    test_size: float = 0.2,
    hyperparameters_by_algorithm: dict[str, dict[str, Any]] | None = None,
    created_by: int | None = None,
) -> dict[str, Any]:
    """Train multiple algorithms on identical splits and select best by validation metric."""
    dataset = get_dataset_detail(db, dataset_id)
    if not dataset.target_column or not dataset.task_type:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Select and validate a target column on this dataset before training.",
        )

    resolved_task = task_type or dataset.task_type
    if resolved_task != dataset.task_type:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Dataset task_type is '{dataset.task_type}', cannot compare '{resolved_task}' models.",
        )

    algos = algorithms or list(ESTIMATOR_REGISTRY[resolved_task].keys())
    if not algos:
        raise HTTPException(status_code=400, detail="At least one algorithm must be provided.")

    df = load_reference_dataframe(dataset)
    hp_map = hyperparameters_by_algorithm or {}

    trained_versions: list[ModelVersion] = []
    for algo in algos:
        version = train_and_register_version(
            db=db,
            dataset=dataset,
            df=df,
            model_name=model_name,
            task_type=resolved_task,
            algorithm=algo,
            hyperparameters=hp_map.get(algo, {}),
            test_size=test_size,
            trigger_source="comparison",
            created_by=created_by,
        )
        trained_versions.append(version)

    # Select best model strictly on validation primary_metric_value
    best_version = max(trained_versions, key=lambda v: v.primary_metric_value)
    ranked = sorted(trained_versions, key=lambda v: v.primary_metric_value, reverse=True)

    return {
        "dataset_id": dataset.id,
        "task_type": resolved_task,
        "selection_metric": best_version.primary_metric_name,
        "best_version": best_version,
        "candidates": ranked,
    }


def _assert_no_duplicate_active_job(db: Session, dataset_id: int, model_name: str) -> None:
    """Prevent duplicate in-flight training or AutoML jobs for the same dataset & model name."""
    active = db.scalar(
        select(TrainingJob).where(
            TrainingJob.dataset_id == dataset_id,
            TrainingJob.model_name == model_name.strip(),
            TrainingJob.status.in_(["QUEUED", "RUNNING"]),
        )
    )
    if active:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                f"Training job #{active.id} is already {active.status} for "
                f"dataset #{dataset_id} and model '{model_name.strip()}'."
            ),
        )


def recover_stale_training_jobs(db: Session) -> int:
    """Mark leftover QUEUED or RUNNING training jobs as FAILED after server restart."""
    stale = list(
        db.scalars(
            select(TrainingJob).where(TrainingJob.status.in_(["QUEUED", "RUNNING"]))
        )
    )
    now = datetime.now(timezone.utc)
    for job in stale:
        job.status = "FAILED"
        job.stage = "FAILED"
        job.error_message = "Interrupted by application restart."
        job.completed_at = now
        job.logs = [
            *list(job.logs or []),
            f"[{now.strftime('%H:%M:%S')}] FAILED: Interrupted by application restart.",
        ]
    if stale:
        db.commit()
    return len(stale)


def create_training_job(
    db: Session,
    dataset_id: int,
    model_name: str,
    task_type: str | None,
    algorithm: str,
    hyperparameters: dict[str, Any],
    test_size: float,
    started_by: int | None = None,
) -> TrainingJob:
    """Validate inputs and create a queued single-algorithm TrainingJob record."""
    dataset = get_dataset_detail(db, dataset_id)
    if not dataset.target_column or not dataset.task_type:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Select and validate a target column on this dataset before training.",
        )
    resolved_task = task_type or dataset.task_type
    if dataset.task_type != resolved_task:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Dataset task_type is '{dataset.task_type}', "
                f"cannot train '{resolved_task}' job."
            ),
        )
    _assert_no_duplicate_active_job(db, dataset_id, model_name)
    build_estimator(resolved_task, algorithm, hyperparameters)

    job = TrainingJob(
        dataset_id=dataset_id,
        model_name=model_name.strip(),
        mode="single",
        algorithm=algorithm,
        current_algorithm=algorithm,
        task_type=resolved_task,
        hyperparameters=hyperparameters,
        test_size=test_size,
        status="QUEUED",
        stage="QUEUED",
        logs=[
            f"[{datetime.now(timezone.utc).strftime('%H:%M:%S')}] QUEUED: Training job created for '{model_name.strip()}' ({algorithm})."
        ],
        duration_ms=0.0,
        started_by=started_by,
    )
    db.add(job)
    db.commit()
    db.refresh(job)
    return job


def create_automl_job(
    db: Session,
    dataset_id: int,
    model_name: str,
    target_column: str | None = None,
    task_type: str | None = None,
    mode: str = "quick_automl",
    algorithms: list[str] | None = None,
    test_size: float = 0.2,
    hyperparameters_by_algorithm: dict[str, dict[str, Any]] | None = None,
    preprocessing_config: dict[str, Any] | None = None,
    time_budget_seconds: int = 120,
    cv_folds: int = 3,
    tuning_mode: str = "default",
    sample_size: int | None = None,
    started_by: int | None = None,
) -> TrainingJob:
    """Validate dataset/target confirmation and queue a persistent Quick or Advanced AutoML job."""
    dataset = get_dataset_detail(db, dataset_id)
    if target_column:
        result = select_dataset_target(
            db=db,
            dataset_id=dataset_id,
            target_column=target_column,
            task_type=task_type,
        )
        dataset = result["dataset"]

    if not dataset.target_column or not dataset.task_type:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Confirm a target column on this dataset before starting AutoML training.",
        )

    resolved_task = task_type or dataset.task_type
    if dataset.task_type != resolved_task and not target_column:
        result = select_dataset_target(
            db=db,
            dataset_id=dataset_id,
            target_column=dataset.target_column,
            task_type=resolved_task,
        )
        dataset = result["dataset"]

    _assert_no_duplicate_active_job(db, dataset_id, model_name)

    algos = algorithms or list(ESTIMATOR_REGISTRY[resolved_task].keys())
    if not algos:
        raise HTTPException(status_code=400, detail="At least one candidate algorithm is required.")
    hp_map = hyperparameters_by_algorithm or {}
    for algo in algos:
        build_estimator(resolved_task, algo, hp_map.get(algo, {}))

    automl_cfg = {
        "algorithms": algos,
        "hyperparameters_by_algorithm": hp_map,
        "preprocessing_config": preprocessing_config,
        "time_budget_seconds": int(time_budget_seconds),
        "cv_folds": int(cv_folds),
        "tuning_mode": tuning_mode,
        "sample_size": sample_size,
    }

    job = TrainingJob(
        dataset_id=dataset_id,
        model_name=model_name.strip(),
        mode=mode,
        algorithm=", ".join(algos),
        current_algorithm=algos[0],
        task_type=resolved_task,
        hyperparameters=automl_cfg,
        test_size=test_size,
        status="QUEUED",
        stage="QUEUED",
        logs=[
            f"[{datetime.now(timezone.utc).strftime('%H:%M:%S')}] QUEUED: {mode} job created for '{model_name.strip()}' with candidates {algos}."
        ],
        duration_ms=0.0,
        started_by=started_by,
    )
    db.add(job)
    db.commit()
    db.refresh(job)
    return job


def cancel_training_job(db: Session, job_id: int) -> TrainingJob:
    """Request cancellation for a QUEUED or RUNNING training job."""
    job = get_training_job(db, job_id)
    if job.status in ("COMPLETED", "FAILED", "CANCELLED"):
        return job
    stamp = datetime.now(timezone.utc).strftime("%H:%M:%S")
    job.cancel_requested = True
    if job.status == "QUEUED":
        job.status = "CANCELLED"
        job.stage = "CANCELLED"
        job.completed_at = datetime.now(timezone.utc)
        job.logs = [*list(job.logs or []), f"[{stamp}] CANCELLED: Queued job cancelled by operator."]
    else:
        job.logs = [*list(job.logs or []), f"[{stamp}] CANCEL_REQUESTED: Stopping cleanly after active stage..."]
    db.commit()
    db.refresh(job)
    return job


def _check_cancel(db: Session, job: TrainingJob) -> None:
    db.refresh(job)
    if job.cancel_requested:
        raise _TrainingCancelledError("Training job cancelled by operator.")


def _execute_automl_job_with_session(db: Session, job: TrainingJob) -> TrainingJob:
    """Execute 6-stage AutoML training, evaluation, comparison, and model registration."""
    started = time.perf_counter()
    cfg = dict(job.hyperparameters or {})
    algos: list[str] = list(cfg.get("algorithms") or ESTIMATOR_REGISTRY[job.task_type].keys())
    hp_map: dict[str, dict[str, Any]] = dict(cfg.get("hyperparameters_by_algorithm") or {})
    custom_prep: dict[str, Any] | None = cfg.get("preprocessing_config")
    time_budget = float(cfg.get("time_budget_seconds", 120))
    cv_folds = int(cfg.get("cv_folds", 3))
    tuning_mode = str(cfg.get("tuning_mode", "default"))
    sample_size = cfg.get("sample_size")

    def _record_stage(stage: str, msg: str, current_algo: str | None = None) -> None:
        stamp = datetime.now(timezone.utc).strftime("%H:%M:%S")
        job.stage = stage
        if current_algo is not None:
            job.current_algorithm = current_algo
        job.logs = [*list(job.logs or []), f"[{stamp}] {stage}: {msg}"]
        db.commit()

    job.status = "RUNNING"
    _record_stage("DATASET_VALIDATION", f"Validating dataset #{job.dataset_id} for {job.task_type} ({job.mode}).")

    try:
        _check_cancel(db, job)
        dataset = get_dataset_detail(db, job.dataset_id)
        if not dataset.target_column or not dataset.task_type:
            raise ValueError("Target column must be confirmed before AutoML execution.")
        raw_df = load_raw_dataframe(dataset)

        _check_cancel(db, job)
        _record_stage("DATA_PREPROCESSING", "Checking cached preprocessing splits & preparing leakage-free pipeline.")

        sampling_info: dict[str, Any] = {
            "sampling_applied": False,
            "original_rows": int(len(raw_df)),
            "used_rows": int(len(raw_df)),
        }

        if sample_size is not None and int(sample_size) < len(raw_df):
            n_keep = max(30, int(sample_size))
            if job.task_type == "classification" and raw_df[dataset.target_column].nunique() >= 2:
                sampled_df, _ = train_test_split_helper(raw_df, dataset.target_column, n_keep)
            else:
                sampled_df = raw_df.sample(n=n_keep, random_state=42).reset_index(drop=True)
            sampling_info = {
                "sampling_applied": True,
                "original_rows": int(len(raw_df)),
                "used_rows": int(len(sampled_df)),
            }
            _record_stage(
                "DATA_PREPROCESSING",
                f"User-controlled sampling applied: using {len(sampled_df)}/{len(raw_df)} rows.",
            )
            X_tr, X_val, y_tr, y_val = split_features_and_target(
                df=sampled_df[([c for c in (custom_prep or {}).get("selected_features", [])] or [c for c in sampled_df.columns if c != dataset.target_column]) + [dataset.target_column]],
                target_column=dataset.target_column,
                task_type=job.task_type,
                test_size=job.test_size,
                time_column=(custom_prep or {}).get("time_column"),
            )
            splits = (X_tr, X_val, y_tr, y_val, None, None)
            work_df = sampled_df
        else:
            cached_ready = (
                custom_prep is None
                and dataset.preprocessing_status == "PREPROCESSED"
                and dataset.train_path
                and dataset.val_path
                and Path(dataset.train_path).exists()
                and Path(dataset.val_path).exists()
            )
            if cached_ready:
                _record_stage("DATA_PREPROCESSING", "Reusing cached leakage-free train/validation/test splits.")
            else:
                val_ratio = max(0.10, min(0.35, float(job.test_size)))
                test_ratio = 0.15
                train_ratio = round(1.0 - val_ratio - test_ratio, 4)
                prep_payload = {
                    "target_column": dataset.target_column,
                    "task_type": job.task_type,
                    "remove_duplicates": True,
                    "missing_numeric_strategy": "median",
                    "missing_categorical_strategy": "most_frequent",
                    "scaling_strategy": "standard",
                    "encoding_strategy": "onehot",
                    "outlier_strategy": "none",
                    "split_strategy": "auto",
                    "train_ratio": train_ratio,
                    "val_ratio": val_ratio,
                    "test_ratio": test_ratio,
                    "stratify": True,
                    **(custom_prep or {}),
                }
                dataset = preprocess_dataset(db=db, dataset_id=dataset.id, config=prep_payload)
                _record_stage("DATA_PREPROCESSING", "Generated fresh leakage-free train/validation/test splits.")

            work_df = load_reference_dataframe(dataset)
            splits = _resolve_splits(
                dataset=dataset,
                df=work_df,
                task_type=job.task_type,
                test_size=job.test_size,
                trigger_source=job.mode,
            )

        trained_versions: list[ModelVersion] = []
        candidate_errors: dict[str, str] = {}

        for idx, algo in enumerate(algos):
            _check_cancel(db, job)
            elapsed_s = time.perf_counter() - started
            if idx > 0 and elapsed_s >= time_budget:
                _record_stage(
                    "COMPARING_RESULTS",
                    f"Time budget ({time_budget:.0f}s) reached after {idx} candidate(s); comparing completed models.",
                )
                break

            _record_stage(
                "TRAINING_CANDIDATES",
                f"Training candidate {idx + 1}/{len(algos)}: {algo} (tuning={tuning_mode}, cv={cv_folds}).",
                current_algo=algo,
            )
            try:
                version = train_and_register_version(
                    db=db,
                    dataset=dataset,
                    df=work_df,
                    model_name=job.model_name,
                    task_type=job.task_type,
                    algorithm=algo,
                    hyperparameters=hp_map.get(algo, {}),
                    test_size=job.test_size,
                    trigger_source=job.mode,
                    created_by=job.started_by,
                    stage_callback=lambda st, m, a=algo: _record_stage(
                        "EVALUATING_MODELS" if st == "EVALUATING_VALIDATION" else ("SAVING_RECOMMENDED_MODEL" if st == "SAVING_ARTIFACT" else "TRAINING_CANDIDATES"),
                        f"[{a}] {m}",
                        current_algo=a,
                    ),
                    cv_folds=cv_folds,
                    tuning_mode=tuning_mode,
                    resolved_splits=splits,
                )
                trained_versions.append(version)
            except Exception as cand_exc:
                candidate_errors[algo] = str(cand_exc)
                _record_stage("TRAINING_CANDIDATES", f"Candidate {algo} failed: {cand_exc}", current_algo=algo)

        if not trained_versions:
            raise RuntimeError(
                f"All candidate algorithms failed: {candidate_errors or 'No models produced.'}"
            )

        _check_cancel(db, job)
        _record_stage("COMPARING_RESULTS", f"Ranking {len(trained_versions)} candidate model(s) on validation metrics.")

        ranked = sorted(
            trained_versions,
            key=lambda v: v.primary_metric_value if v.primary_metric_value is not None else -1e9,
            reverse=True,
        )
        best = ranked[0]
        runner_up = ranked[1] if len(ranked) > 1 else None
        gap = (
            round(float(best.primary_metric_value - runner_up.primary_metric_value), 4)
            if runner_up and best.primary_metric_value is not None and runner_up.primary_metric_value is not None
            else None
        )
        train_val_gap = (
            round(abs(float(best.metrics.get("train_primary_metric", 0)) - float(best.primary_metric_value)), 4)
            if best.primary_metric_value is not None and best.metrics.get("train_primary_metric") is not None
            else None
        )
        reason_parts = [
            f"Recommended {best.algorithm} ({best.version_tag}) with validation {best.primary_metric_name} = {best.primary_metric_value:.4f}"
        ]
        if runner_up and gap is not None:
            reason_parts.append(f"(+{gap:.4f} ahead of {runner_up.algorithm})")
        if train_val_gap is not None:
            reason_parts.append(f"and train-validation gap {train_val_gap:.4f}")
        recommended_reason = " ".join(reason_parts) + "."

        _record_stage("SAVING_RECOMMENDED_MODEL", recommended_reason, current_algo=best.algorithm)

        job.model_id = best.model_id
        job.model_version_id = best.id
        job.current_algorithm = best.algorithm
        job.duration_ms = round((time.perf_counter() - started) * 1000.0, 2)
        job.status = "COMPLETED"
        job.completed_at = datetime.now(timezone.utc)
        job.result_summary = {
            "mode": job.mode,
            "selection_metric": best.primary_metric_name,
            "best_version_id": best.id,
            "recommended_reason": recommended_reason,
            "sampling": sampling_info,
            "time_budget_seconds": time_budget,
            "cv_folds": cv_folds,
            "tuning_mode": tuning_mode,
            "candidate_errors": candidate_errors,
            "candidate_ids": [v.id for v in ranked],
        }
        _record_stage(
            "COMPLETED",
            f"AutoML finished cleanly in {job.duration_ms:.1f} ms. Winner: {best.algorithm} ({best.version_tag}).",
            current_algo=best.algorithm,
        )
        db.refresh(job)
        return job
    except _TrainingCancelledError as cancel_exc:
        job.duration_ms = round((time.perf_counter() - started) * 1000.0, 2)
        job.status = "CANCELLED"
        job.stage = "CANCELLED"
        job.error_message = str(cancel_exc)
        job.completed_at = datetime.now(timezone.utc)
        _record_stage("CANCELLED", "Training stopped cleanly by operator request.")
        db.refresh(job)
        return job
    except Exception as exc:
        job.duration_ms = round((time.perf_counter() - started) * 1000.0, 2)
        job.status = "FAILED"
        job.error_message = str(exc)
        job.completed_at = datetime.now(timezone.utc)
        _record_stage("FAILED", f"AutoML training failed: {exc}")
        db.refresh(job)
        return job


def train_test_split_helper(df: pd.DataFrame, target_col: str, n_keep: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified row sampler when user explicitly enables dataset sampling."""
    from sklearn.model_selection import train_test_split as _tts

    y = df[target_col]
    strat = y if y.nunique() >= 2 and int(y.value_counts().min()) >= 2 else None
    sampled, rest = _tts(df, train_size=n_keep, random_state=42, stratify=strat)
    return sampled.reset_index(drop=True), rest.reset_index(drop=True)


def execute_training_job_with_session(db: Session, job_id: int) -> TrainingJob:
    """Run a queued TrainingJob (single or AutoML) using an existing SQLAlchemy session."""
    job = db.get(TrainingJob, job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Training job {job_id} not found.")
    if job.status == "CANCELLED" or job.cancel_requested:
        return job
    if job.mode in ("quick_automl", "advanced"):
        return _execute_automl_job_with_session(db, job)

    started = time.perf_counter()

    def _record_stage(stage: str, msg: str) -> None:
        stamp = datetime.now(timezone.utc).strftime("%H:%M:%S")
        job.stage = stage
        job.logs = [*list(job.logs or []), f"[{stamp}] {stage}: {msg}"]
        db.commit()

    job.status = "RUNNING"
    _record_stage("VALIDATING_DATASET", f"Loading dataset #{job.dataset_id} and verifying target column.")

    try:
        _check_cancel(db, job)
        dataset = get_dataset_detail(db, job.dataset_id)
        df = load_reference_dataframe(dataset)
        version = train_and_register_version(
            db=db,
            dataset=dataset,
            df=df,
            model_name=job.model_name,
            task_type=job.task_type,
            algorithm=job.algorithm,
            hyperparameters=job.hyperparameters or {},
            test_size=job.test_size,
            trigger_source="manual",
            created_by=job.started_by,
            stage_callback=_record_stage,
        )
        job.model_id = version.model_id
        job.model_version_id = version.id
        job.duration_ms = round((time.perf_counter() - started) * 1000.0, 2)
        job.status = "COMPLETED"
        job.completed_at = datetime.now(timezone.utc)
        _record_stage(
            "COMPLETED",
            f"Registered {version.version_tag} ({version.primary_metric_name}={version.primary_metric_value}) in {job.duration_ms:.1f} ms.",
        )
        db.refresh(job)
        return job
    except _TrainingCancelledError as cancel_exc:
        job.duration_ms = round((time.perf_counter() - started) * 1000.0, 2)
        job.status = "CANCELLED"
        job.stage = "CANCELLED"
        job.error_message = str(cancel_exc)
        job.completed_at = datetime.now(timezone.utc)
        _record_stage("CANCELLED", "Training stopped cleanly by operator request.")
        db.refresh(job)
        return job
    except Exception as exc:
        job.duration_ms = round((time.perf_counter() - started) * 1000.0, 2)
        job.status = "FAILED"
        job.error_message = str(exc)
        job.completed_at = datetime.now(timezone.utc)
        _record_stage("FAILED", f"Training failed: {exc}")
        db.refresh(job)
        return job


def execute_training_job_background(job_id: int) -> None:
    """Background task entry point opening an isolated DB session."""
    db = SessionLocal()
    try:
        execute_training_job_with_session(db, job_id)
    finally:
        db.close()


def list_training_jobs(db: Session) -> list[TrainingJob]:
    """List training jobs ordered newest first."""
    return list(db.scalars(select(TrainingJob).order_by(TrainingJob.created_at.desc())))


def get_training_job(db: Session, job_id: int) -> TrainingJob:
    """Fetch a single TrainingJob or raise 404."""
    job = db.get(TrainingJob, job_id)
    if not job:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Training job {job_id} not found.",
        )
    return job
