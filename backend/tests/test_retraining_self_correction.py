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
def sc_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Provide authenticated TestClient for self-correction and retraining tests."""
    storage_root = tmp_path / "storage"
    storage_root.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(settings, "storage_dir", storage_root)
    monkeypatch.setattr(settings, "watchdog_enabled", False)

    engine = create_engine(
        f"sqlite:///{tmp_path / 'phase8.db'}",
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
                    "email": "retrain@modelguard.ai",
                    "full_name": "Self Correction Ops",
                    "password": "password123",
                },
            )
            headers = {"Authorization": f"Bearer {reg.json()['access_token']}"}
            yield client, headers
    finally:
        app.dependency_overrides.clear()
        engine.dispose()


def _csv_bytes(df: pd.DataFrame) -> bytes:
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")


def _deploy_four_feature_model(client: TestClient, headers: dict):
    rng = np.random.default_rng(303)
    n = 120
    f1 = rng.normal(50, 5, n)
    f2 = rng.normal(10, 2, n)
    f3 = rng.uniform(0, 1, n)
    f4 = rng.uniform(100, 200, n)
    y = ((f1 > 50) & (f3 > 0.4)).astype(int)
    df = pd.DataFrame({"f1": f1, "f2": f2, "f3": f3, "f4": f4, "y": y})

    ds_id = client.post(
        "/api/v1/datasets/upload",
        headers=headers,
        files={"file": ("four.csv", _csv_bytes(df), "text/csv")},
        data={"name": "four_features", "target_column": "y"},
    ).json()["id"]

    v1_id = client.post(
        "/api/v1/training/start",
        headers=headers,
        json={
            "dataset_id": ds_id,
            "model_name": "SelfCorrectingModel",
            "algorithm": "RandomForestClassifier",
            "hyperparameters": {"n_estimators": 30},
            "run_sync": True,
        },
    ).json()["model_version_id"]

    client.post(
        "/api/v1/deployments/deploy",
        headers=headers,
        json={"model_version_id": v1_id, "notes": "Champion v1"},
    )
    return v1_id, df


def test_single_feature_drift_does_not_retrain_and_pending_labels_rule(sc_client) -> None:
    """Verify 1-feature drift does not trigger retraining and missing labels defer retraining."""
    client, headers = sc_client
    v1_id, ref_df = _deploy_four_feature_model(client, headers)

    # Shift ONLY f1 out of 4 features (unlabeled)
    single_shift = ref_df[["f1", "f2", "f3", "f4"]].sample(40, random_state=1).copy()
    single_shift["f1"] = single_shift["f1"] + 60.0
    client.post(
        "/api/v1/monitoring/incoming/upload",
        headers=headers,
        files={"file": ("single_shift.csv", _csv_bytes(single_shift), "text/csv")},
    )

    wd_resp = client.post("/api/v1/watchdog/run-now", headers=headers)
    assert wd_resp.status_code == 200
    assert wd_resp.json()["drift_detected"] is True
    assert wd_resp.json()["action_taken"] == "Single-Feature Drift Logged — Retraining Not Triggered"

    # Manual trigger without labeled production outcomes -> PENDING_LABELED_DATA
    pend = client.post(
        "/api/v1/retraining/trigger",
        headers=headers,
        json={"trigger_reason": "Check pending labels", "use_demo_dataset": False},
    )
    assert pend.status_code == 201
    assert pend.json()["status"] == "PENDING_LABELED_DATA"
    assert pend.json()["promoted"] is False


def test_successful_rejected_manual_approval_and_auto_rollback(sc_client) -> None:
    """Test rejected challenger, manual approval promotion, successful auto-promotion, and health rollback."""
    client, headers = sc_client
    v1_id, ref_df = _deploy_four_feature_model(client, headers)

    # Upload 30 labeled production records
    rng = np.random.default_rng(404)
    prod_df = pd.DataFrame(
        {
            "f1": rng.normal(75, 5, 30),
            "f2": rng.normal(10, 2, 30),
            "f3": rng.uniform(0, 1, 30),
            "f4": rng.uniform(100, 200, 30),
        }
    )
    prod_df["y"] = (prod_df["f3"] > 0.4).astype(int)
    client.post(
        "/api/v1/monitoring/incoming/upload",
        headers=headers,
        files={"file": ("prod_labeled.csv", _csv_bytes(prod_df), "text/csv")},
    )

    # 1. Rejected scenario: set impossibly high min_improvement_delta (0.45)
    client.put(
        "/api/v1/watchdog/config",
        headers=headers,
        json={
            "enabled": True,
            "interval_seconds": 60,
            "min_incoming_records": 10,
            "allow_auto_retrain": True,
            "retraining_approval_mode": "auto",
            "min_drifted_features_for_retrain": 2,
            "auto_rollback_on_failure": True,
            "psi_warning_threshold": 0.10,
            "psi_critical_threshold": 0.25,
            "drift_share_threshold": 0.30,
            "performance_drop_threshold": 0.05,
            "missing_rate_warning_threshold": 0.05,
            "cooldown_minutes": 0,
            "min_improvement_delta": 0.45,
        },
    )
    rej = client.post(
        "/api/v1/retraining/trigger",
        headers=headers,
        json={"trigger_reason": "Should be rejected by gate"},
    )
    assert rej.status_code == 201
    rej_data = rej.json()
    assert rej_data["status"] == "REJECTED"
    assert rej_data["promoted"] is False
    assert rej_data["comparison_summary"]["rejection_reason"] is not None
    # Champion v1 must still be active
    assert client.get("/api/v1/deployments/active", headers=headers).json()["model_version_id"] == v1_id

    # 2. Manual approval mode scenario
    client.put(
        "/api/v1/watchdog/config",
        headers=headers,
        json={
            "enabled": True,
            "interval_seconds": 60,
            "min_incoming_records": 10,
            "allow_auto_retrain": True,
            "retraining_approval_mode": "manual_approval",
            "min_drifted_features_for_retrain": 2,
            "auto_rollback_on_failure": True,
            "psi_warning_threshold": 0.10,
            "psi_critical_threshold": 0.25,
            "drift_share_threshold": 0.30,
            "performance_drop_threshold": 0.05,
            "missing_rate_warning_threshold": 0.05,
            "cooldown_minutes": 0,
            "min_improvement_delta": -0.05,
        },
    )
    awaiting = client.post(
        "/api/v1/retraining/trigger",
        headers=headers,
        json={"trigger_reason": "Manual approval test"},
    )
    assert awaiting.status_code == 201
    assert awaiting.json()["status"] == "AWAITING_APPROVAL"
    assert awaiting.json()["promoted"] is False
    assert awaiting.json()["comparison_summary"]["feature_compatible"] is True
    assert awaiting.json()["comparison_summary"]["prediction_compatible"] is True

    # Approve and promote challenger -> v2 becomes active
    approved = client.post(f"/api/v1/retraining/{awaiting.json()['id']}/approve", headers=headers)
    assert approved.status_code == 200
    assert approved.json()["status"] == "COMPLETED"
    assert approved.json()["promoted"] is True
    v2_id = approved.json()["challenger_version_id"]
    assert client.get("/api/v1/deployments/active", headers=headers).json()["model_version_id"] == v2_id

    # 3. Automatic health rollback: send inverted labels for newly promoted v2
    bad_prod = pd.DataFrame(
        {
            "f1": rng.normal(50, 4, 15),
            "f2": rng.normal(10, 2, 15),
            "f3": [0.9] * 15,
            "f4": rng.uniform(100, 200, 15),
            "y": [0] * 15,  # Inverted against f3 > 0.4 -> severe drop
        }
    )
    client.post(
        "/api/v1/monitoring/incoming/upload",
        headers=headers,
        files={"file": ("bad_v2.csv", _csv_bytes(bad_prod), "text/csv")},
    )
    rb_tick = client.post("/api/v1/watchdog/run-now", headers=headers)
    assert rb_tick.status_code == 200
    assert "Auto-Rolled Back" in rb_tick.json()["action_taken"]
    assert client.get("/api/v1/deployments/active", headers=headers).json()["model_version_id"] == v1_id
