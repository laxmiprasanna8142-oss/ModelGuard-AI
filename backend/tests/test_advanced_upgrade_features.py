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
from app.db.session import get_db
from app.main import app


@pytest.fixture()
def upgrade_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    storage_root = tmp_path / "storage"
    storage_root.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(settings, "storage_dir", storage_root)
    monkeypatch.setattr(settings, "watchdog_enabled", False)
    monkeypatch.setattr(settings, "auth_required", True)

    engine = create_engine(
        f"sqlite:///{tmp_path / 'upgrade.db'}",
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
            eng = client.post(
                "/api/v1/auth/register",
                json={
                    "email": "eng@modelguard.ai",
                    "full_name": "Engineer",
                    "password": "Password!123",
                    "role": "ml_engineer",
                },
            )
            viewer = client.post(
                "/api/v1/auth/register",
                json={
                    "email": "viewer@modelguard.ai",
                    "full_name": "Auditor Viewer",
                    "password": "Password!123",
                    "role": "viewer",
                },
            )
            assert eng.status_code == 201 and viewer.status_code == 201
            yield (
                client,
                {"Authorization": f"Bearer {eng.json()['access_token']}"},
                {"Authorization": f"Bearer {viewer.json()['access_token']}"},
            )
    finally:
        app.dependency_overrides.clear()
        engine.dispose()


def _csv_bytes(df: pd.DataFrame) -> bytes:
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")


def test_shap_csv_reports_schema_changes_jobs_and_rbac(upgrade_client) -> None:
    """Verify SHAP global/local explainability, CSV reports, schema change detection, background jobs, and RBAC."""
    client, eng_headers, viewer_headers = upgrade_client

    rng = np.random.default_rng(77)
    n = 90
    f1 = rng.normal(50, 10, n)
    f2 = rng.uniform(0.1, 0.9, n)
    y = ((f1 > 49) & (f2 > 0.45)).astype(int)
    df = pd.DataFrame({"credit_score": f1, "utilization": f2, "approved": y})

    # Viewer role is blocked from mutating uploads/deployments/retraining/watchdog config
    viewer_upload = client.post(
        "/api/v1/datasets/upload",
        headers=viewer_headers,
        files={"file": ("v.csv", _csv_bytes(df), "text/csv")},
        data={"name": "denied"},
    )
    assert viewer_upload.status_code == 403

    # Engineer uploads, trains RandomForestClassifier & LogisticRegression
    ds_resp = client.post(
        "/api/v1/datasets/upload",
        headers=eng_headers,
        files={"file": ("credit.csv", _csv_bytes(df), "text/csv")},
        data={"name": "credit_data", "target_column": "approved"},
    )
    assert ds_resp.status_code == 201
    ds_id = ds_resp.json()["id"]

    rf_job = client.post(
        "/api/v1/training/start",
        headers=eng_headers,
        json={
            "dataset_id": ds_id,
            "model_name": "ExplainableCredit",
            "algorithm": "RandomForestClassifier",
            "hyperparameters": {"n_estimators": 20},
            "run_sync": True,
        },
    ).json()
    lr_job = client.post(
        "/api/v1/training/start",
        headers=eng_headers,
        json={
            "dataset_id": ds_id,
            "model_name": "ExplainableCreditLinear",
            "algorithm": "LogisticRegression",
            "run_sync": True,
        },
    ).json()
    v_rf = rf_job["model_version_id"]
    v_lr = lr_job["model_version_id"]

    # Global SHAP on TreeExplainer + LinearExplainer
    shap_rf = client.get(f"/api/v1/models/versions/{v_rf}/explain", headers=viewer_headers)
    assert shap_rf.status_code == 200
    assert shap_rf.json()["explainer"] == "TreeExplainer"
    assert len(shap_rf.json()["global_shap"]) == 2

    shap_lr = client.get(f"/api/v1/models/versions/{v_lr}/explain", headers=viewer_headers)
    assert shap_lr.status_code == 200
    assert shap_lr.json()["explainer"] == "LinearExplainer"

    # Deploy RF & make prediction -> Local SHAP explanation
    dep = client.post(
        "/api/v1/deployments/deploy",
        headers=eng_headers,
        json={"model_version_id": v_rf},
    )
    assert dep.status_code == 201
    assert client.post(
        "/api/v1/deployments/deploy",
        headers=viewer_headers,
        json={"model_version_id": v_lr},
    ).status_code == 403

    pred = client.post(
        "/api/v1/predictions/predict",
        headers=eng_headers,
        json={"features": {"credit_score": 70.0, "utilization": 0.7}},
    )
    assert pred.status_code == 200
    pred_id = pred.json()["id"]

    local_shap = client.get(f"/api/v1/predictions/{pred_id}/explain", headers=viewer_headers)
    assert local_shap.status_code == 200
    assert len(local_shap.json()["contributions"]) == 2

    # Schema change check on incoming batch CSV (extra unexpected column)
    batch_extra = pd.DataFrame(
        {
            "credit_score": [60.0] * 10,
            "utilization": [0.5] * 10,
            "unexpected_col": ["x"] * 10,
        }
    )
    ing = client.post(
        "/api/v1/monitoring/incoming/upload",
        headers=eng_headers,
        files={"file": ("extra.csv", _csv_bytes(batch_extra), "text/csv")},
    )
    assert ing.status_code == 201
    assert ing.json()["schema_changes"]["schema_changed"] is True
    assert "unexpected_col" in ing.json()["schema_changes"]["unexpected_columns"]

    drift_res = client.post(
        "/api/v1/monitoring/drift/run",
        headers=eng_headers,
        json={"window_size": 50},
    )
    assert drift_res.status_code == 201
    assert "schema_changes" in drift_res.json()["dataset_comparison"]

    # Background Task Management endpoint
    jobs_resp = client.get("/api/v1/watchdog/jobs", headers=viewer_headers)
    assert jobs_resp.status_code == 200
    assert "scheduled_jobs" in jobs_resp.json()
    assert len(jobs_resp.json()["training_jobs"]) >= 2

    # CSV Reports endpoint across report types
    for rtype in ("overview", "drift", "predictions", "alerts", "watchdog"):
        csv_resp = client.get(f"/api/v1/reports/csv?report_type={rtype}", headers=viewer_headers)
        assert csv_resp.status_code == 200
        assert "text/csv" in csv_resp.headers["content-type"]
        assert len(csv_resp.text.splitlines()) >= 1
