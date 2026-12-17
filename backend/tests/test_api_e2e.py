import io
import os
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
def api_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Provide an isolated TestClient with temporary storage and database."""
    storage_root = tmp_path / "storage"
    storage_root.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(settings, "storage_dir", storage_root)
    monkeypatch.setattr(settings, "watchdog_enabled", False)

    db_url = os.getenv("TEST_DATABASE_URL") or f"sqlite:///{tmp_path / 'test.db'}"
    connect_args = {"check_same_thread": False} if db_url.startswith("sqlite") else {}
    test_engine = create_engine(db_url, connect_args=connect_args, future=True)
    TestingSessionLocal = sessionmaker(
        bind=test_engine,
        autocommit=False,
        autoflush=False,
        expire_on_commit=False,
    )
    Base.metadata.create_all(bind=test_engine)

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    try:
        with TestClient(app) as client:
            yield client
    finally:
        app.dependency_overrides.clear()
        test_engine.dispose()


def _make_sample_csv(n_rows: int = 80, shifted: bool = False) -> bytes:
    rng = np.random.default_rng(42 if not shifted else 99)
    income = rng.normal(70000 if not shifted else 32000, 10000, size=n_rows)
    dti = rng.uniform(0.1, 0.4, size=n_rows) if not shifted else rng.uniform(0.55, 0.95, size=n_rows)
    util = rng.uniform(0.1, 0.5, size=n_rows) if not shifted else rng.uniform(0.7, 0.99, size=n_rows)
    emp = rng.choice(["full_time", "part_time", "self_employed"], size=n_rows)
    target = ((dti + util) > 0.65).astype(int)
    df = pd.DataFrame(
        {
            "income_annual": np.round(income, 2),
            "debt_to_income": np.round(dti, 4),
            "credit_utilization": np.round(util, 4),
            "employment_type": emp,
            "default_flag": target,
        }
    )
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")


def test_full_mlops_backend_pipeline(api_client: TestClient) -> None:
    """End-to-end test covering all Phase 2 REST APIs and ML self-correction loop."""
    # 1. Authentication (unauthenticated blocked, register, login, /me)
    unauth = api_client.get("/api/v1/datasets")
    assert unauth.status_code == 401

    reg = api_client.post(
        "/api/v1/auth/register",
        json={
            "email": "engineer@modelguard.ai",
            "full_name": "Test Engineer",
            "password": "securepassword123",
        },
    )
    assert reg.status_code == 201
    token = reg.json()["access_token"]

    login = api_client.post(
        "/api/v1/auth/login",
        json={"email": "engineer@modelguard.ai", "password": "securepassword123"},
    )
    assert login.status_code == 200
    headers = {"Authorization": f"Bearer {login.json()['access_token']}"}
    assert token

    me = api_client.get("/api/v1/auth/me", headers=headers)
    assert me.status_code == 200
    assert me.json()["email"] == "engineer@modelguard.ai"

    # 2. Dataset upload, list, and detail
    csv_bytes = _make_sample_csv(80, shifted=False)
    up = api_client.post(
        "/api/v1/datasets/upload",
        headers=headers,
        files={"file": ("credit_risk.csv", csv_bytes, "text/csv")},
        data={"name": "credit_risk", "target_column": "default_flag"},
    )
    assert up.status_code == 201
    dataset_id = up.json()["id"]
    assert up.json()["task_type"] == "classification"
    assert len(up.json()["columns"]) == 5

    ds_list = api_client.get("/api/v1/datasets", headers=headers)
    assert ds_list.status_code == 200
    assert len(ds_list.json()) == 1

    ds_detail = api_client.get(f"/api/v1/datasets/{dataset_id}", headers=headers)
    assert ds_detail.status_code == 200

    # 3. Training start, status check, and list
    train_resp = api_client.post(
        "/api/v1/training/start",
        headers=headers,
        json={
            "dataset_id": dataset_id,
            "model_name": "CreditRiskModel",
            "task_type": "classification",
            "algorithm": "RandomForestClassifier",
            "test_size": 0.2,
            "hyperparameters": {"n_estimators": 30},
            "run_sync": True,
        },
    )
    assert train_resp.status_code == 202
    job_data = train_resp.json()
    assert job_data["status"] == "COMPLETED"
    version_id = job_data["model_version_id"]
    assert version_id is not None

    job_check = api_client.get(f"/api/v1/training/{job_data['id']}", headers=headers)
    assert job_check.status_code == 200
    jobs_list = api_client.get("/api/v1/training", headers=headers)
    assert jobs_list.status_code == 200 and len(jobs_list.json()) == 1

    # 4. Registry & metrics
    models_resp = api_client.get("/api/v1/models", headers=headers)
    assert models_resp.status_code == 200 and len(models_resp.json()) == 1
    versions_resp = api_client.get("/api/v1/models/versions", headers=headers)
    assert versions_resp.status_code == 200 and len(versions_resp.json()) == 1
    metrics_resp = api_client.get(f"/api/v1/models/versions/{version_id}/metrics", headers=headers)
    assert metrics_resp.status_code == 200
    assert "f1_score" in metrics_resp.json()["metrics"]

    # 5. Deployments
    dep_resp = api_client.post(
        "/api/v1/deployments/deploy",
        headers=headers,
        json={"model_version_id": version_id, "notes": "Initial deploy"},
    )
    assert dep_resp.status_code == 201
    deployment_id = dep_resp.json()["id"]

    active_dep = api_client.get("/api/v1/deployments/active", headers=headers)
    assert active_dep.status_code == 200
    assert active_dep.json()["model_version_id"] == version_id

    # 6. Predictions (single, batch, feedback, list)
    single_pred = api_client.post(
        "/api/v1/predictions/predict",
        headers=headers,
        json={
            "features": {
                "income_annual": 71000,
                "debt_to_income": 0.25,
                "credit_utilization": 0.30,
                "employment_type": "full_time",
            }
        },
    )
    assert single_pred.status_code == 200
    pred_id = single_pred.json()["id"]

    fb = api_client.post(
        f"/api/v1/predictions/{pred_id}/feedback",
        headers=headers,
        json={"actual_value": 0},
    )
    assert fb.status_code == 200 and fb.json()["is_labeled"] is True

    # Log drifted batch with delayed labels to exercise drift + performance + watchdog
    drifted_records = [
        {
            "income_annual": 28000 + i * 200,
            "debt_to_income": 0.72 + (i % 5) * 0.04,
            "credit_utilization": 0.85,
            "employment_type": "part_time",
        }
        for i in range(12)
    ]
    batch_pred = api_client.post(
        "/api/v1/predictions/predict/batch",
        headers=headers,
        json={"records": drifted_records},
    )
    assert batch_pred.status_code == 200 and len(batch_pred.json()) == 12
    for idx, rec in enumerate(batch_pred.json()):
        api_client.post(
            f"/api/v1/predictions/{rec['id']}/feedback",
            headers=headers,
            json={"actual_value": int(idx % 2)},
        )

    pred_list = api_client.get("/api/v1/predictions", headers=headers)
    assert pred_list.status_code == 200 and len(pred_list.json()) == 13

    # 7. Drift detection & reports
    drift_run = api_client.post(
        "/api/v1/monitoring/drift/run",
        headers=headers,
        json={"window_size": 100},
    )
    assert drift_run.status_code == 201
    drift_data = drift_run.json()
    assert drift_data["max_psi"] > 0.25
    assert drift_data["dataset_drift_detected"] is True
    report_id = drift_data["id"]

    # 8. Performance monitoring
    perf_run = api_client.post(
        "/api/v1/monitoring/performance/run",
        headers=headers,
        json={"window_size": 100},
    )
    assert perf_run.status_code == 201
    assert perf_run.json()["labeled_count"] >= 5

    mon_records = api_client.get("/api/v1/monitoring/records", headers=headers)
    assert mon_records.status_code == 200 and len(mon_records.json()) >= 2

    # 9. Watchdog config, manual run-now, history
    wd_status = api_client.get("/api/v1/watchdog/status", headers=headers)
    assert wd_status.status_code == 200

    wd_cfg = api_client.put(
        "/api/v1/watchdog/config",
        headers=headers,
        json={
            "enabled": True,
            "interval_seconds": 45,
            "psi_warning_threshold": 0.10,
            "psi_critical_threshold": 0.25,
            "drift_share_threshold": 0.30,
            "performance_drop_threshold": 0.05,
            "cooldown_minutes": 10,
            "min_improvement_delta": -0.05,
        },
    )
    assert wd_cfg.status_code == 200 and wd_cfg.json()["interval_seconds"] == 45

    wd_run = api_client.post("/api/v1/watchdog/run-now", headers=headers)
    assert wd_run.status_code == 200
    assert wd_run.json()["samples_checked"] >= 10

    wd_hist = api_client.get("/api/v1/watchdog/history", headers=headers)
    assert wd_hist.status_code == 200 and len(wd_hist.json()) >= 1

    # 10. Manual retraining trigger & history
    ret_resp = api_client.post(
        "/api/v1/retraining/trigger",
        headers=headers,
        json={"trigger_reason": "API test manual retraining"},
    )
    assert ret_resp.status_code == 201
    ret_list = api_client.get("/api/v1/retraining", headers=headers)
    assert ret_list.status_code == 200 and len(ret_list.json()) >= 1

    # Compare versions
    versions_after = api_client.get("/api/v1/models/versions", headers=headers).json()
    assert len(versions_after) >= 2
    comp = api_client.get(
        f"/api/v1/models/versions/compare?champion_id={versions_after[-1]['id']}&challenger_id={versions_after[0]['id']}",
        headers=headers,
    )
    assert comp.status_code == 200

    # Rollback test
    rb = api_client.post(f"/api/v1/deployments/rollback/{deployment_id}", headers=headers)
    assert rb.status_code == 200

    # 11. Alerts & acknowledge
    alerts_resp = api_client.get("/api/v1/alerts", headers=headers)
    assert alerts_resp.status_code == 200 and len(alerts_resp.json()) >= 1
    first_alert_id = alerts_resp.json()[0]["id"]
    ack_resp = api_client.post(f"/api/v1/alerts/{first_alert_id}/acknowledge", headers=headers)
    assert ack_resp.status_code == 200 and ack_resp.json()["acknowledged"] is True

    # 12. Reports & Overview
    rep_list = api_client.get("/api/v1/reports", headers=headers)
    assert rep_list.status_code == 200 and len(rep_list.json()) >= 1
    rep_dl = api_client.get(f"/api/v1/reports/{report_id}/download", headers=headers)
    assert rep_dl.status_code == 200 and "feature_psi" in rep_dl.text

    overview = api_client.get("/api/v1/monitoring/overview", headers=headers)
    assert overview.status_code == 200
    assert overview.json()["kpis"]["total_models"] >= 2
