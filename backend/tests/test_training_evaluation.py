import io
from pathlib import Path

from fastapi.testclient import TestClient
import joblib
import numpy as np
import pandas as pd
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.core.config import settings
from app.db.base import Base
import app.db.models  # noqa: F401
from app.db.session import get_db
from app.main import app


@pytest.fixture()
def auth_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Provide authenticated TestClient with isolated storage and database."""
    storage_root = tmp_path / "storage"
    storage_root.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(settings, "storage_dir", storage_root)
    monkeypatch.setattr(settings, "watchdog_enabled", False)

    engine = create_engine(
        f"sqlite:///{tmp_path / 'phase4.db'}",
        connect_args={"check_same_thread": False},
        future=True,
    )
    TestingSession = sessionmaker(bind=engine, autocommit=False, autoflush=False, expire_on_commit=False)
    Base.metadata.create_all(bind=engine)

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
                    "email": "trainer@modelguard.ai",
                    "full_name": "ML Trainer",
                    "password": "password123",
                },
            )
            headers = {"Authorization": f"Bearer {reg.json()['access_token']}"}
            yield client, headers, storage_root
    finally:
        app.dependency_overrides.clear()
        engine.dispose()


def test_classification_training_comparison_and_joblib_reload(auth_client) -> None:
    """Test all 3 classification algorithms, validation selection, confusion matrix, feature importance, and Joblib reload."""
    client, headers, storage_root = auth_client

    rng = np.random.default_rng(101)
    n = 120
    x1 = rng.normal(0, 1, n)
    x2 = rng.normal(5, 2, n)
    cat = rng.choice(["A", "B", "C"], size=n)
    y = ((x1 + 0.3 * (cat == "A").astype(float)) > 0.1).astype(int)
    df = pd.DataFrame({"signal": x1, "noise": x2, "segment": cat, "label": y})

    buf = io.StringIO()
    df.to_csv(buf, index=False)

    up = client.post(
        "/api/v1/datasets/upload",
        headers=headers,
        files={"file": ("cls.csv", buf.getvalue().encode("utf-8"), "text/csv")},
        data={"name": "cls_dataset", "target_column": "label"},
    )
    assert up.status_code == 201
    dataset_id = up.json()["id"]
    assert up.json()["task_type"] == "classification"

    # Verify supported algorithms endpoint
    algos = client.get("/api/v1/training/algorithms/classification", headers=headers)
    assert algos.status_code == 200
    assert {a["algorithm"] for a in algos.json()} == {
        "LogisticRegression",
        "RandomForestClassifier",
        "GradientBoostingClassifier",
    }

    # Compare all 3 classification models
    comp = client.post(
        "/api/v1/training/compare",
        headers=headers,
        json={
            "dataset_id": dataset_id,
            "model_name": "ClassifierSuite",
            "hyperparameters_by_algorithm": {
                "RandomForestClassifier": {"n_estimators": 25},
                "GradientBoostingClassifier": {"n_estimators": 25},
            },
        },
    )
    assert comp.status_code == 201
    data = comp.json()
    assert data["task_type"] == "classification"
    assert data["selection_metric"] == "f1_score"
    assert len(data["candidates"]) == 3

    best = data["best_version"]
    assert best["training_duration_ms"] > 0
    assert best["target_column"] == "label"
    assert set(best["feature_columns"]) == {"signal", "noise", "segment"}
    assert len(best["feature_importance"]) > 0
    for key in ("accuracy", "precision", "recall", "f1_score", "confusion_matrix"):
        assert key in best["metrics"]

    # Ensure Joblib artifact can be reloaded directly without retraining
    joblib_files = list((storage_root / "models").glob("*.joblib"))
    assert len(joblib_files) == 3
    bundle = joblib.load(joblib_files[0])
    assert bundle["target_column"] == "label"
    assert bundle["feature_columns"] == ["signal", "noise", "segment"]
    assert "preprocessing_info" in bundle
    preds = bundle["pipeline"].predict(df[["signal", "noise", "segment"]].head(5))
    assert len(preds) == 5


def test_regression_training_comparison_and_joblib_reload(auth_client) -> None:
    """Test all 3 regression algorithms, MAE/MSE/RMSE/R2 metrics, feature importance, and Joblib reload."""
    client, headers, storage_root = auth_client

    rng = np.random.default_rng(202)
    n = 120
    sq_ft = rng.uniform(800, 3200, n)
    rooms = rng.integers(2, 7, n)
    city = rng.choice(["north", "south", "west"], size=n)
    price = 120.0 * sq_ft + 15000.0 * rooms + rng.normal(0, 5000, n)
    df = pd.DataFrame(
        {"sq_ft": sq_ft, "rooms": rooms, "city": city, "price": np.round(price, 2)}
    )

    buf = io.StringIO()
    df.to_csv(buf, index=False)

    up = client.post(
        "/api/v1/datasets/upload",
        headers=headers,
        files={"file": ("reg.csv", buf.getvalue().encode("utf-8"), "text/csv")},
        data={"name": "reg_dataset", "target_column": "price"},
    )
    assert up.status_code == 201
    dataset_id = up.json()["id"]
    assert up.json()["task_type"] == "regression"

    # Compare all 3 regression models
    comp = client.post(
        "/api/v1/training/compare",
        headers=headers,
        json={
            "dataset_id": dataset_id,
            "model_name": "PriceRegressorSuite",
            "hyperparameters_by_algorithm": {
                "RandomForestRegressor": {"n_estimators": 25},
                "GradientBoostingRegressor": {"n_estimators": 25},
            },
        },
    )
    assert comp.status_code == 201
    data = comp.json()
    assert data["task_type"] == "regression"
    assert data["selection_metric"] == "r2_score"
    assert len(data["candidates"]) == 3

    best = data["best_version"]
    assert best["training_duration_ms"] > 0
    assert best["primary_metric_value"] > 0.8
    assert len(best["feature_importance"]) > 0
    for key in ("mae", "mse", "rmse", "r2_score"):
        assert key in best["metrics"]

    # Verify Joblib artifact reloads cleanly and predicts numeric outputs
    joblib_files = list((storage_root / "models").glob("*.joblib"))
    assert len(joblib_files) == 3
    bundle = joblib.load(joblib_files[0])
    preds = bundle["pipeline"].predict(df[["sq_ft", "rooms", "city"]].head(4))
    assert len(preds) == 4
    assert all(isinstance(float(x), float) for x in preds)
