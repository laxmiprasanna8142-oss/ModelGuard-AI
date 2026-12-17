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
def deploy_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Provide authenticated TestClient with isolated storage and database."""
    storage_root = tmp_path / "storage"
    storage_root.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(settings, "storage_dir", storage_root)
    monkeypatch.setattr(settings, "watchdog_enabled", False)

    engine = create_engine(
        f"sqlite:///{tmp_path / 'phase5.db'}",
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
                    "email": "deployer@modelguard.ai",
                    "full_name": "Deploy Engineer",
                    "password": "password123",
                },
            )
            headers = {"Authorization": f"Bearer {reg.json()['access_token']}"}
            yield client, headers, storage_root
    finally:
        app.dependency_overrides.clear()
        engine.dispose()


def test_classification_deployment_validation_and_lifecycle(deploy_client) -> None:
    """Verify classification deployment, Joblib serving fidelity, input validation, and lifecycle states."""
    client, headers, storage_root = deploy_client

    rng = np.random.default_rng(11)
    n = 80
    df = pd.DataFrame(
        {
            "income": rng.normal(65000, 10000, n),
            "dti": rng.uniform(0.1, 0.7, n),
            "employment": rng.choice(["full_time", "part_time"], size=n),
            "defaulted": (rng.uniform(0, 1, n) > 0.5).astype(int),
        }
    )
    buf = io.StringIO()
    df.to_csv(buf, index=False)

    ds_id = client.post(
        "/api/v1/datasets/upload",
        headers=headers,
        files={"file": ("cls_dep.csv", buf.getvalue().encode("utf-8"), "text/csv")},
        data={"name": "cls_dep", "target_column": "defaulted"},
    ).json()["id"]

    # Train v1 and v2
    v1_id = client.post(
        "/api/v1/training/start",
        headers=headers,
        json={
            "dataset_id": ds_id,
            "model_name": "DefaultClassifier",
            "algorithm": "RandomForestClassifier",
            "hyperparameters": {"n_estimators": 20},
            "run_sync": True,
        },
    ).json()["model_version_id"]

    v2_id = client.post(
        "/api/v1/training/start",
        headers=headers,
        json={
            "dataset_id": ds_id,
            "model_name": "DefaultClassifier",
            "algorithm": "LogisticRegression",
            "run_sync": True,
        },
    ).json()["model_version_id"]

    # Verify initial lifecycle status is Ready for deployment
    versions_before = {
        v["id"]: v["status"]
        for v in client.get("/api/v1/models/versions", headers=headers).json()
    }
    assert versions_before[v1_id] == "Ready for deployment"

    # Deploy v1 -> Deployed
    dep1 = client.post(
        "/api/v1/deployments/deploy",
        headers=headers,
        json={"model_version_id": v1_id, "notes": "Deploy v1"},
    )
    assert dep1.status_code == 201

    detailed = client.get("/api/v1/deployments/detailed?active_only=true", headers=headers)
    assert detailed.status_code == 200 and len(detailed.json()) == 1
    assert detailed.json()[0]["lifecycle_status"] == "Deployed"
    assert detailed.json()[0]["feature_columns"] == ["income", "dti", "employment"]

    # Validation checks: missing column & bad numeric type
    missing_resp = client.post(
        "/api/v1/predictions/predict",
        headers=headers,
        json={"model_version_id": v1_id, "features": {"income": 60000, "dti": 0.2}},
    )
    assert missing_resp.status_code == 400

    bad_type_resp = client.post(
        "/api/v1/predictions/predict",
        headers=headers,
        json={
            "model_version_id": v1_id,
            "features": {"income": "not-a-number", "dti": 0.2, "employment": "full_time"},
        },
    )
    assert bad_type_resp.status_code == 400

    # Valid prediction must match direct Joblib pipeline output
    sample_features = {"income": 70000.0, "dti": 0.25, "employment": "full_time"}
    pred_resp = client.post(
        "/api/v1/predictions/predict",
        headers=headers,
        json={"model_version_id": v1_id, "features": sample_features},
    )
    assert pred_resp.status_code == 200
    pred_data = pred_resp.json()
    assert pred_data["prediction_probabilities"] is not None

    v1_joblib = [p for p in (storage_root / "models").glob("model_*_v1_*.joblib")][0]
    bundle = joblib.load(v1_joblib)
    expected_pred = int(bundle["pipeline"].predict(pd.DataFrame([sample_features]))[0])
    assert pred_data["predicted_value"] == expected_pred

    # Lifecycle transitions to Monitoring after prediction
    v1_after_pred = client.get(f"/api/v1/models/versions/{v1_id}/metrics", headers=headers).json()
    assert v1_after_pred["status"] == "Monitoring"

    # Deploy v2 -> v1 becomes Archived
    client.post(
        "/api/v1/deployments/deploy",
        headers=headers,
        json={"model_version_id": v2_id, "notes": "Promote v2"},
    )
    versions_after = {
        v["id"]: v["status"]
        for v in client.get("/api/v1/models/versions", headers=headers).json()
    }
    assert versions_after[v1_id] == "Archived"
    assert versions_after[v2_id] == "Deployed"


def test_regression_deployment_and_prediction_fidelity(deploy_client) -> None:
    """Verify regression model deployment, preprocessing reuse, and exact numerical output."""
    client, headers, storage_root = deploy_client

    rng = np.random.default_rng(22)
    n = 90
    area = rng.uniform(900, 3000, n)
    bedrooms = rng.integers(1, 6, n)
    zone = rng.choice(["urban", "suburban"], size=n)
    price = 150.0 * area + 20000.0 * bedrooms + rng.normal(0, 1500, n)
    df = pd.DataFrame(
        {"area": area, "bedrooms": bedrooms, "zone": zone, "price": np.round(price, 2)}
    )
    buf = io.StringIO()
    df.to_csv(buf, index=False)

    ds_id = client.post(
        "/api/v1/datasets/upload",
        headers=headers,
        files={"file": ("reg_dep.csv", buf.getvalue().encode("utf-8"), "text/csv")},
        data={"name": "reg_dep", "target_column": "price"},
    ).json()["id"]

    reg_v1_id = client.post(
        "/api/v1/training/start",
        headers=headers,
        json={
            "dataset_id": ds_id,
            "model_name": "HousePriceReg",
            "algorithm": "LinearRegression",
            "run_sync": True,
        },
    ).json()["model_version_id"]

    dep = client.post(
        "/api/v1/deployments/deploy",
        headers=headers,
        json={"model_version_id": reg_v1_id},
    )
    assert dep.status_code == 201

    features = {"area": 2000.0, "bedrooms": 3, "zone": "urban"}
    pred = client.post(
        "/api/v1/predictions/predict",
        headers=headers,
        json={"model_version_id": reg_v1_id, "features": features},
    )
    assert pred.status_code == 200
    pred_val = float(pred.json()["predicted_value"])
    assert pred.json()["prediction_probabilities"] is None

    # Compare against direct Joblib pipeline prediction
    joblib_file = list((storage_root / "models").glob("*.joblib"))[0]
    bundle = joblib.load(joblib_file)
    expected = round(float(bundle["pipeline"].predict(pd.DataFrame([features]))[0]), 6)
    assert pred_val == pytest.approx(expected, rel=1e-5)

    # Confirm prediction record persisted
    history = client.get(f"/api/v1/predictions?model_version_id={reg_v1_id}", headers=headers)
    assert history.status_code == 200 and len(history.json()) == 1
