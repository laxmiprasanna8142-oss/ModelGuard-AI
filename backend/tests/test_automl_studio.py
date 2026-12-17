import io
from pathlib import Path

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.core.config import settings
from app.db.base import Base
import app.db.models  # noqa: F401
from app.db.models import TrainingJob
from app.db.session import get_db
from app.main import app
from app.services import training_service


def _csv_bytes(df: pd.DataFrame) -> bytes:
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")


@pytest.fixture()
def automl_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Provide isolated SQLite TestClient for AutoML Studio Scenarios 1-10."""
    storage_root = tmp_path / "storage"
    storage_root.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(settings, "storage_dir", storage_root)
    monkeypatch.setattr(settings, "watchdog_enabled", False)

    engine = create_engine(
        f"sqlite:///{tmp_path / 'automl.db'}",
        connect_args={"check_same_thread": False},
        future=True,
    )
    TestingSession = sessionmaker(
        bind=engine, autocommit=False, autoflush=False, expire_on_commit=False
    )
    Base.metadata.create_all(bind=engine)
    monkeypatch.setattr(training_service, "SessionLocal", TestingSession)

    def override_db():
        db = TestingSession()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_db
    try:
        with TestClient(app) as client:
            reg = client.post(
                "/api/v1/auth/register",
                json={
                    "email": "automl@modelguard.ai",
                    "full_name": "AutoML Operator",
                    "password": "Password!2026",
                    "role": "ml_engineer",
                },
            )
            assert reg.status_code == 201
            headers = {"Authorization": f"Bearer {reg.json()['access_token']}"}
            yield client, headers, TestingSession
    finally:
        app.dependency_overrides.clear()
        engine.dispose()


def test_automl_classification_regression_missing_categorical_deploy_and_predict(
    automl_env,
) -> None:
    """Verify Scenarios 1, 2, 3, 4, 5, 8, 9, 10: target hint, missing values, categoricals, AutoML comparison, registry, deploy, predict."""
    client, headers, _ = automl_env
    rng = np.random.default_rng(2026)
    n = 110

    # Classification dataset WITH missing numeric/categorical values & target suggestion
    income = rng.normal(70000, 9000, n)
    income[::11] = np.nan
    debt = rng.uniform(0.10, 0.55, n)
    tier = rng.choice(["gold", "silver", "bronze"], p=[0.4, 0.4, 0.2], size=n).astype(object)
    tier[::15] = None
    approved = ((np.nan_to_num(income, nan=70000) > 68000) & (debt < 0.36)).astype(int)

    cls_df = pd.DataFrame(
        {
            "income": np.round(income, 2),
            "debt_ratio": np.round(debt, 4),
            "tier": tier,
            "approved": approved,
        }
    )
    up_cls = client.post(
        "/api/v1/datasets/upload",
        headers=headers,
        files={"file": ("cls_raw.csv", _csv_bytes(cls_df), "text/csv")},
        data={"name": "automl_credit"},
    )
    assert up_cls.status_code == 201
    cls_ds = up_cls.json()
    # Rule: Never assume target column without user confirmation
    assert cls_ds["target_column"] is None
    assert cls_ds["quality_report"]["target_recommendation"]["suggested_column"] == "approved"
    assert cls_ds["quality_report"]["target_recommendation"]["suggested_task_type"] == "classification"

    # Attempting AutoML before confirming target must reject cleanly
    no_tgt = client.post(
        "/api/v1/training/automl",
        headers=headers,
        json={"dataset_id": cls_ds["id"], "model_name": "ShouldWaitTarget"},
    )
    assert no_tgt.status_code == 400

    # Quick AutoML confirming target, 3-fold CV, async background execution
    quick_cls = client.post(
        "/api/v1/training/automl",
        headers=headers,
        json={
            "dataset_id": cls_ds["id"],
            "model_name": "AutoMLCredit",
            "target_column": "approved",
            "task_type": "classification",
            "mode": "quick_automl",
            "cv_folds": 3,
            "run_sync": False,
        },
    )
    assert quick_cls.status_code == 202
    cls_job = client.get(f"/api/v1/training/{quick_cls.json()['id']}", headers=headers).json()
    assert cls_job["status"] == "COMPLETED"
    assert cls_job["stage"] == "COMPLETED"
    assert cls_job["duration_ms"] > 0
    assert len(cls_job["result_summary"]["candidate_ids"]) == 3
    assert "Recommended" in cls_job["result_summary"]["recommended_reason"]
    best_cls_id = cls_job["model_version_id"]

    # Rule: Do NOT auto-deploy unless explicitly requested
    active_deps = client.get("/api/v1/deployments?active_only=true", headers=headers).json()
    assert len(active_deps) == 0

    # Registry + Deploy + Real Prediction with missing/categorical features
    versions = client.get("/api/v1/models/versions", headers=headers).json()
    assert len(versions) == 3
    dep_resp = client.post(
        "/api/v1/deployments/deploy",
        headers=headers,
        json={"model_version_id": best_cls_id, "notes": "Deploy Quick AutoML winner"},
    )
    assert dep_resp.status_code == 201

    pred_cls = client.post(
        "/api/v1/predictions/predict",
        headers=headers,
        json={
            "model_version_id": best_cls_id,
            "features": {"income": 76000.0, "debt_ratio": 0.21, "tier": "gold"},
        },
    )
    assert pred_cls.status_code == 200
    assert pred_cls.json()["model_version_id"] == best_cls_id
    assert pred_cls.json()["prediction_confidence"] is not None

    # Regression dataset + Advanced AutoML (RandomizedSearchCV + sampling + cached prep)
    sq_ft = rng.uniform(800, 3200, n)
    rooms = rng.integers(2, 7, n)
    neighborhood = rng.choice(["north", "south", "east"], size=n)
    price = 130.0 * sq_ft + 15000.0 * rooms + rng.normal(0, 4500, n)
    reg_df = pd.DataFrame(
        {"sq_ft": sq_ft, "rooms": rooms, "neighborhood": neighborhood, "price": np.round(price, 2)}
    )
    reg_ds = client.post(
        "/api/v1/datasets/upload",
        headers=headers,
        files={"file": ("reg_raw.csv", _csv_bytes(reg_df), "text/csv")},
        data={"name": "automl_housing"},
    ).json()

    adv_reg = client.post(
        "/api/v1/training/automl",
        headers=headers,
        json={
            "dataset_id": reg_ds["id"],
            "model_name": "AutoMLHousing",
            "target_column": "price",
            "task_type": "regression",
            "mode": "advanced",
            "tuning_mode": "randomized",
            "cv_folds": 3,
            "time_budget_seconds": 60,
            "sample_size": 90,
            "run_sync": True,
        },
    )
    assert adv_reg.status_code == 202
    reg_job = adv_reg.json()
    assert reg_job["status"] == "COMPLETED"
    assert reg_job["result_summary"]["sampling"]["sampling_applied"] is True
    assert reg_job["result_summary"]["sampling"]["used_rows"] == 90
    best_reg_id = reg_job["model_version_id"]
    best_reg_ver = next(v for v in client.get("/api/v1/models/versions", headers=headers).json() if v["id"] == best_reg_id)
    for m_key in ("mae", "mse", "rmse", "r2_score"):
        assert m_key in best_reg_ver["metrics"]


def test_automl_cancellation_failure_recovery_and_duplicate_guard(automl_env) -> None:
    """Verify Scenarios 6 & 7: job cancellation, failed job handling, stale recovery, and duplicate active job prevention."""
    client, headers, TestingSession = automl_env
    rng = np.random.default_rng(99)
    df = pd.DataFrame(
        {
            "x1": rng.normal(0, 1, 60),
            "x2": rng.normal(5, 2, 60),
            "target": (rng.random(60) > 0.5).astype(int),
        }
    )
    ds_id = client.post(
        "/api/v1/datasets/upload",
        headers=headers,
        files={"file": ("cancel_test.csv", _csv_bytes(df), "text/csv")},
        data={"name": "cancel_ds", "target_column": "target"},
    ).json()["id"]

    # 1. Simulate in-flight duplicate guard & cancellation
    db = TestingSession()
    try:
        queued = TrainingJob(
            dataset_id=ds_id,
            model_name="CancelTarget",
            mode="quick_automl",
            algorithm="LogisticRegression, RandomForestClassifier",
            current_algorithm="LogisticRegression",
            task_type="classification",
            hyperparameters={"algorithms": ["LogisticRegression"]},
            test_size=0.2,
            status="QUEUED",
            stage="QUEUED",
            logs=["QUEUED"],
        )
        db.add(queued)
        db.commit()
        db.refresh(queued)
        queued_id = queued.id
    finally:
        db.close()

    # Duplicate active job for same dataset_id + model_name returns 409 Conflict
    dup_resp = client.post(
        "/api/v1/training/automl",
        headers=headers,
        json={"dataset_id": ds_id, "model_name": "CancelTarget"},
    )
    assert dup_resp.status_code == 409

    # Cancel queued job cleanly
    cancel_resp = client.post(f"/api/v1/training/{queued_id}/cancel", headers=headers)
    assert cancel_resp.status_code == 200
    assert cancel_resp.json()["status"] == "CANCELLED"
    assert cancel_resp.json()["cancel_requested"] is True

    # 2. Failed training job recovery (invalid runtime hyperparameter n_estimators=-5)
    fail_resp = client.post(
        "/api/v1/training/automl",
        headers=headers,
        json={
            "dataset_id": ds_id,
            "model_name": "BrokenJob",
            "mode": "advanced",
            "algorithms": ["RandomForestClassifier"],
            "hyperparameters_by_algorithm": {"RandomForestClassifier": {"n_estimators": -5}},
            "run_sync": True,
        },
    )
    assert fail_resp.status_code == 202
    assert fail_resp.json()["status"] == "FAILED"
    assert fail_resp.json()["error_message"]

    # 3. Simulate server crash leaving a RUNNING job and verify startup recovery marks it FAILED
    db2 = TestingSession()
    try:
        stale = TrainingJob(
            dataset_id=ds_id,
            model_name="CrashedMidRun",
            mode="quick_automl",
            algorithm="RandomForestClassifier",
            task_type="classification",
            status="RUNNING",
            stage="TRAINING_CANDIDATES",
            logs=["RUNNING"],
        )
        db2.add(stale)
        db2.commit()
        stale_id = stale.id

        recovered = training_service.recover_stale_training_jobs(db2)
        assert recovered >= 1
        refreshed = db2.get(TrainingJob, stale_id)
        assert refreshed.status == "FAILED"
        assert "restart" in refreshed.error_message.lower()
    finally:
        db2.close()
