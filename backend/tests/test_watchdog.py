import io
from pathlib import Path
import time

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

from app.core.config import settings
from app.db.base import Base
import app.db.models  # noqa: F401
from app.db.models import ModelVersion, WatchdogExecutionHistory, WatchdogSettings
from app.db.session import get_db
from app.main import app
from app.services import watchdog_service


@pytest.fixture()
def wd_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Provide isolated TestClient, SessionLocal factory, and storage root."""
    storage_root = tmp_path / "storage"
    storage_root.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(settings, "storage_dir", storage_root)
    monkeypatch.setattr(settings, "watchdog_enabled", False)

    engine = create_engine(
        f"sqlite:///{tmp_path / 'phase7.db'}",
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
    monkeypatch.setattr(watchdog_service, "SessionLocal", TestingSession)
    try:
        with TestClient(app) as client:
            reg = client.post(
                "/api/v1/auth/register",
                json={
                    "email": "watchdog@modelguard.ai",
                    "full_name": "Watchdog Ops",
                    "password": "password123",
                },
            )
            headers = {"Authorization": f"Bearer {reg.json()['access_token']}"}
            yield client, headers, TestingSession
    finally:
        watchdog_service.stop_watchdog_scheduler()
        app.dependency_overrides.clear()
        engine.dispose()


def _csv_bytes(df: pd.DataFrame) -> bytes:
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")


def _setup_deployed_model(client: TestClient, headers: dict, name: str, seed: int = 50):
    rng = np.random.default_rng(seed)
    n = 100
    income = rng.normal(70000, 6000, n)
    dti = rng.uniform(0.15, 0.35, n)
    target = ((income < 66000) | (dti > 0.28)).astype(int)
    df = pd.DataFrame({"income": np.round(income, 2), "dti": np.round(dti, 4), "y": target})

    ds_id = client.post(
        "/api/v1/datasets/upload",
        headers=headers,
        files={"file": (f"{name}.csv", _csv_bytes(df), "text/csv")},
        data={"name": name, "target_column": "y"},
    ).json()["id"]

    v_id = client.post(
        "/api/v1/training/start",
        headers=headers,
        json={
            "dataset_id": ds_id,
            "model_name": name,
            "algorithm": "RandomForestClassifier",
            "hyperparameters": {"n_estimators": 20},
            "run_sync": True,
        },
    ).json()["model_version_id"]

    client.post(
        "/api/v1/deployments/deploy",
        headers=headers,
        json={"model_version_id": v_id},
    )
    return v_id, df


def test_watchdog_apscheduler_no_duplicates_and_drift_reaction(wd_env) -> None:
    """Verify APScheduler ticks automatically, prevents duplicate jobs, reacts to drift, and verifies recovery."""
    client, headers, TestingSession = wd_env
    v_id, ref_df = _setup_deployed_model(client, headers, "WatchdogModelA", seed=12)

    # Configure short interval (1s) and disable auto-retrain first to verify Retraining Required status
    cfg_resp = client.put(
        "/api/v1/watchdog/config",
        headers=headers,
        json={
            "enabled": True,
            "interval_seconds": 1,
            "min_incoming_records": 10,
            "allow_auto_retrain": False,
            "psi_warning_threshold": 0.10,
            "psi_critical_threshold": 0.25,
            "drift_share_threshold": 0.30,
            "performance_drop_threshold": 0.05,
            "missing_rate_warning_threshold": 0.05,
            "cooldown_minutes": 0,
            "min_improvement_delta": -0.05,
        },
    )
    assert cfg_resp.status_code == 200

    # Start scheduler twice to simulate restart/re-registration and verify no duplicate jobs
    watchdog_service.start_watchdog_scheduler(TestingSession)
    watchdog_service.start_watchdog_scheduler(TestingSession)
    assert watchdog_service.is_scheduler_running() is True
    assert watchdog_service.get_scheduled_job_count() == 1

    # Wait briefly for at least 1 scheduled APScheduler tick
    time.sleep(1.6)
    watchdog_service.stop_watchdog_scheduler()

    hist_after_sched = client.get("/api/v1/watchdog/history", headers=headers).json()
    assert len(hist_after_sched) >= 1

    # Deliberately introduce strongly drifted incoming data
    drifted_df = pd.DataFrame(
        {
            "income": [22000.0 + i * 100 for i in range(25)],
            "dti": [0.85] * 25,
        }
    )
    client.post(
        "/api/v1/monitoring/incoming/upload",
        headers=headers,
        files={"file": ("drifted.csv", _csv_bytes(drifted_df), "text/csv")},
        data={"model_version_id": str(v_id)},
    )

    run_resp = client.post("/api/v1/watchdog/run-now", headers=headers)
    assert run_resp.status_code == 200
    assert run_resp.json()["health_status"] == "Retraining Required"
    assert run_resp.json()["drift_detected"] is True
    assert len(run_resp.json()["detected_issues"]) >= 1

    # Now enable auto-retrain and verify Watchdog self-corrects
    client.put(
        "/api/v1/watchdog/config",
        headers=headers,
        json={
            "enabled": True,
            "interval_seconds": 60,
            "min_incoming_records": 10,
            "allow_auto_retrain": True,
            "psi_warning_threshold": 0.10,
            "psi_critical_threshold": 0.25,
            "drift_share_threshold": 0.30,
            "performance_drop_threshold": 0.05,
            "missing_rate_warning_threshold": 0.05,
            "cooldown_minutes": 0,
            "min_improvement_delta": -0.05,
        },
    )
    auto_run_unlabeled = client.post("/api/v1/watchdog/run-now", headers=headers)
    assert auto_run_unlabeled.status_code == 200
    assert auto_run_unlabeled.json()["action_taken"] == "Retraining Pending Labeled Data"

    # Now upload labeled drifted outcomes so auto-retrain can proceed legitimately
    labeled_drifted_df = pd.DataFrame(
        {
            "income": [22000.0 + i * 100 for i in range(25)],
            "dti": [0.85] * 25,
            "y": [1 if i % 3 != 0 else 0 for i in range(25)],
        }
    )
    client.post(
        "/api/v1/monitoring/incoming/upload",
        headers=headers,
        files={"file": ("drifted_labeled.csv", _csv_bytes(labeled_drifted_df), "text/csv")},
        data={"model_version_id": str(v_id)},
    )
    auto_run = client.post("/api/v1/watchdog/run-now", headers=headers)
    assert auto_run.status_code == 200
    assert auto_run.json()["health_status"] in ("Recovery Verified", "Drift Detected")
    assert "Auto-Retrain" in auto_run.json()["action_taken"]


def test_watchdog_fault_isolation_and_recovery_verified(wd_env) -> None:
    """If Model A fails (missing Joblib file), Watchdog logs Monitoring Failed and continues monitoring Model B."""
    client, headers, TestingSession = wd_env
    v_a, _ = _setup_deployed_model(client, headers, "FaultyModelA", seed=21)
    v_b, ref_b = _setup_deployed_model(client, headers, "HealthyModelB", seed=22)

    # Give Model B clean incoming data so it has >= min_incoming_records
    clean_b = ref_b[["income", "dti"]].sample(40, random_state=42)
    client.post(
        "/api/v1/monitoring/incoming/upload",
        headers=headers,
        files={"file": ("clean_b.csv", _csv_bytes(clean_b), "text/csv")},
        data={"model_version_id": str(v_b)},
    )

    # Corrupt Model A's artifact_path & clear bundle cache to force Monitoring Failed
    db = TestingSession()
    try:
        ver_a = db.get(ModelVersion, v_a)
        ver_a.artifact_path = str(Path(ver_a.artifact_path).parent / "nonexistent_missing.joblib")
        cfg = watchdog_service.get_or_create_watchdog_settings(db)
        cfg.min_incoming_records = 10
        db.commit()

        histories = watchdog_service.run_watchdog_cycle(db, force=True)
        by_ver = {h.model_version_id: h for h in histories}
        assert by_ver[v_a].health_status == "Monitoring Failed"
        assert by_ver[v_a].error_message is not None
        assert by_ver[v_b].health_status == "Healthy"

        # Seed a prior Drift Detected record for v_b and verify next clean tick yields Recovery Verified
        prior = WatchdogExecutionHistory(
            model_version_id=v_b,
            model_name="HealthyModelB (v1)",
            health_status="Drift Detected",
            samples_checked=15,
            action_taken="Simulated prior drift",
        )
        db.add(prior)
        db.commit()

        histories_rec = watchdog_service.run_watchdog_cycle(db, force=True)
        by_ver_rec = {h.model_version_id: h for h in histories_rec}
        assert by_ver_rec[v_b].health_status == "Recovery Verified"
    finally:
        db.close()
