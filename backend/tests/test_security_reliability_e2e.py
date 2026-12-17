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
from app.db.models import Dataset, User
from app.db.session import _sanitize_db_error, get_db
from app.main import app
from app.services.deployment_service import _LOADED_BUNDLES
from app.services.retraining_service import _get_model_lock
from app.services.watchdog_service import get_scheduled_job_count, start_watchdog_scheduler, stop_watchdog_scheduler


@pytest.fixture()
def p10_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Provide isolated SQLite DB, temp storage, and authenticated client for Phase 10 tests."""
    storage_root = tmp_path / "storage"
    storage_root.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(settings, "storage_dir", storage_root)
    monkeypatch.setattr(settings, "watchdog_enabled", False)
    monkeypatch.setattr(settings, "auth_required", True)

    engine = create_engine(
        f"sqlite:///{tmp_path / 'phase10.db'}",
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
                    "email": "security-lead@modelguard.ai",
                    "full_name": "Security Lead",
                    "password": "StrongPassword!123",
                },
            )
            assert reg.status_code == 201
            headers = {"Authorization": f"Bearer {reg.json()['access_token']}"}
            yield client, headers, TestingSession
    finally:
        stop_watchdog_scheduler()
        app.dependency_overrides.clear()
        engine.dispose()


def _csv_bytes(df: pd.DataFrame) -> bytes:
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")


def test_security_auth_validation_and_error_safety(
    p10_client, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify JWT auth enforcement, PBKDF2 hashing, upload/input validation, and DB error redaction."""
    client, headers, TestingSession = p10_client

    # 1. Protected endpoints must reject unauthenticated callers when auth_required=True
    for path in [
        "/api/v1/datasets",
        "/api/v1/models",
        "/api/v1/predictions",
        "/api/v1/alerts",
        "/api/v1/reports/pdf",
        "/api/v1/watchdog/status",
    ]:
        assert client.get(path).status_code == 401

    assert (
        client.get("/api/v1/datasets", headers={"Authorization": "Bearer invalid.jwt.sig"}).status_code
        == 401
    )

    # 2. Password hashing stores PBKDF2-SHA256 digest and wrong password fails cleanly
    db = TestingSession()
    try:
        user = db.query(User).filter(User.email == "security-lead@modelguard.ai").first()
        assert user is not None
        assert user.hashed_password.startswith("pbkdf2_sha256$")
        assert "StrongPassword!123" not in user.hashed_password
    finally:
        db.close()

    bad_login = client.post(
        "/api/v1/auth/login",
        json={"email": "security-lead@modelguard.ai", "password": "wrong"},
    )
    assert bad_login.status_code == 401

    # 3. DB URI credential redaction
    sanitized = _sanitize_db_error(
        "OperationalError: connection to postgresql+psycopg://dbadmin:UltraSecretPw@10.0.0.5:5432/prod failed\nline 2"
    )
    assert "UltraSecretPw" not in sanitized
    assert "postgresql+psycopg://dbadmin:***@10.0.0.5:5432/prod" in sanitized

    # 4. File extension & size limit validation
    non_csv = client.post(
        "/api/v1/datasets/upload",
        headers=headers,
        files={"file": ("malware.exe", b"MZ...", "application/octet-stream")},
        data={"name": "bad_ext"},
    )
    assert non_csv.status_code == 400

    monkeypatch.setattr(settings, "max_upload_size_mb", 0)
    oversized = client.post(
        "/api/v1/datasets/upload",
        headers=headers,
        files={"file": ("big.csv", b"a,b\n1,2\n", "text/csv")},
        data={"name": "too_big"},
    )
    assert oversized.status_code == 413


def test_reliability_large_dataset_failed_job_restart_and_lock(
    p10_client, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify 5,000-row dataset, multi-model registry, failed training isolation, restart reload, and retrain lock."""
    client, headers, TestingSession = p10_client

    rng = np.random.default_rng(101)
    n = 5000
    f1 = rng.normal(50, 10, n)
    f2 = rng.uniform(0, 1, n)
    target = ((f1 > 50) & (f2 > 0.45)).astype(int)
    df = pd.DataFrame({"num_a": f1, "num_b": f2, "label": target})

    up = client.post(
        "/api/v1/datasets/upload",
        headers=headers,
        files={"file": ("large_5k.csv", _csv_bytes(df), "text/csv")},
        data={"name": "large_5k", "target_column": "label"},
    )
    assert up.status_code == 201
    assert up.json()["row_count"] == 5000
    ds_id = up.json()["id"]

    prep = client.post(
        f"/api/v1/datasets/{ds_id}/preprocess",
        headers=headers,
        json={"scaling_strategy": "standard", "test_size": 0.2, "validation_size": 0.15},
    )
    assert prep.status_code == 200

    # Train multiple models on large dataset
    comp = client.post(
        "/api/v1/training/compare",
        headers=headers,
        json={
            "dataset_id": ds_id,
            "model_name": "LargeClassifier",
            "algorithms": ["LogisticRegression", "RandomForestClassifier"],
        },
    )
    assert comp.status_code == 201
    v_best = comp.json()["best_version"]["id"]
    model_id = comp.json()["best_version"]["model_id"]

    # Invalid algorithm fails cleanly
    bad_algo = client.post(
        "/api/v1/training/start",
        headers=headers,
        json={"dataset_id": ds_id, "model_name": "Bad", "algorithm": "NonExistentAlgo", "run_sync": True},
    )
    assert bad_algo.status_code == 400

    # Trigger a training job with invalid runtime hyperparameter -> marks FAILED cleanly without crashing API
    failed_job = client.post(
        "/api/v1/training/start",
        headers=headers,
        json={
            "dataset_id": ds_id,
            "model_name": "WillFailCleanly",
            "algorithm": "RandomForestClassifier",
            "hyperparameters": {"n_estimators": -5},
            "run_sync": True,
        },
    )
    assert failed_job.status_code == 202
    assert failed_job.json()["status"] == "FAILED"
    assert failed_job.json()["error_message"]

    # Deploy best model, clear in-memory Joblib cache (simulating app restart), and verify reload
    dep = client.post(
        "/api/v1/deployments/deploy",
        headers=headers,
        json={"model_version_id": v_best},
    )
    assert dep.status_code == 201
    _LOADED_BUNDLES.clear()

    pred = client.post(
        "/api/v1/predictions/predict",
        headers=headers,
        json={"features": {"num_a": 62.0, "num_b": 0.8}},
    )
    assert pred.status_code == 200

    # Verify prediction input validation rejects missing required feature
    bad_pred = client.post(
        "/api/v1/predictions/predict",
        headers=headers,
        json={"features": {"num_a": 62.0}},
    )
    assert bad_pred.status_code in (400, 422)

    # Verify Watchdog APScheduler restart avoids duplicate jobs
    monkeypatch.setattr(settings, "watchdog_enabled", True)
    start_watchdog_scheduler(db_session_factory=TestingSession)
    start_watchdog_scheduler(db_session_factory=TestingSession)
    assert get_scheduled_job_count() == 1
    stop_watchdog_scheduler()

    # Verify duplicate retraining prevention when model lock is held
    lock = _get_model_lock(model_id)
    assert lock.acquire(blocking=False)
    try:
        dup = client.post(
            "/api/v1/retraining/trigger",
            headers=headers,
            json={"model_id": model_id, "trigger_reason": "Concurrent trigger test"},
        )
        assert dup.status_code == 409
    finally:
        lock.release()


def test_phase10_complete_12_step_demonstration(p10_client) -> None:
    """Exercise all 12 Phase 10 demonstration steps end-to-end."""
    client, headers, _ = p10_client

    rng = np.random.default_rng(2026)
    n = 140
    score = rng.normal(70, 8, n)
    ratio = rng.uniform(0.2, 0.8, n)
    approved = ((score > 68) & (ratio > 0.45)).astype(int)
    df = pd.DataFrame({"credit_score": score, "income_ratio": ratio, "approved": approved})

    # 1. Upload initial dataset
    ds_resp = client.post(
        "/api/v1/datasets/upload",
        headers=headers,
        files={"file": ("demo_credit.csv", _csv_bytes(df), "text/csv")},
        data={"name": "demo_credit", "target_column": "approved"},
    )
    assert ds_resp.status_code == 201
    ds_id = ds_resp.json()["id"]

    # 2 & 3. Train & evaluate model
    tr_resp = client.post(
        "/api/v1/training/start",
        headers=headers,
        json={
            "dataset_id": ds_id,
            "model_name": "CreditApprovalEngine",
            "algorithm": "RandomForestClassifier",
            "hyperparameters": {"n_estimators": 30},
            "run_sync": True,
        },
    )
    assert tr_resp.status_code == 202
    v1_id = tr_resp.json()["model_version_id"]
    metrics_resp = client.get(f"/api/v1/models/versions/{v1_id}/metrics", headers=headers)
    assert metrics_resp.status_code == 200
    assert "f1_score" in metrics_resp.json()["metrics"]

    # 4. Deploy model
    dep_resp = client.post(
        "/api/v1/deployments/deploy",
        headers=headers,
        json={"model_version_id": v1_id, "notes": "Initial production deployment"},
    )
    assert dep_resp.status_code == 201

    # 5. Make live prediction & check prediction history
    pred_resp = client.post(
        "/api/v1/predictions/predict",
        headers=headers,
        json={"features": {"credit_score": 82.0, "income_ratio": 0.72}},
    )
    assert pred_resp.status_code == 200
    hist_resp = client.get("/api/v1/predictions", headers=headers)
    assert hist_resp.status_code == 200
    assert len(hist_resp.json()) >= 1

    # 6 & 7. Introduce shifted distribution (unlabeled) & verify Watchdog detects drift
    drifted_df = pd.DataFrame({"credit_score": [25.0] * 35, "income_ratio": [0.05] * 35})
    client.post(
        "/api/v1/monitoring/incoming/upload",
        headers=headers,
        files={"file": ("drifted.csv", _csv_bytes(drifted_df), "text/csv")},
    )
    wd_resp = client.post("/api/v1/watchdog/run-now", headers=headers)
    assert wd_resp.status_code == 200
    assert wd_resp.json()["drift_detected"] is True

    # 8. Provide actual labeled outcomes
    labeled_df = pd.DataFrame({"credit_score": rng.normal(71, 7, 35), "income_ratio": rng.uniform(0.25, 0.85, 35)})
    labeled_df["approved"] = ((labeled_df["credit_score"] > 68) & (labeled_df["income_ratio"] > 0.45)).astype(int)
    client.post(
        "/api/v1/monitoring/incoming/upload",
        headers=headers,
        files={"file": ("labeled_outcomes.csv", _csv_bytes(labeled_df), "text/csv")},
    )
    perf_resp = client.post(
        "/api/v1/monitoring/performance/run",
        headers=headers,
        json={"window_size": 35},
    )
    assert perf_resp.status_code == 201
    assert perf_resp.json()["performance_status"] == "AVAILABLE"

    # 9, 10 & 11. Trigger retraining -> compare champion/challenger -> replacement or rejection decision
    ret_resp = client.post(
        "/api/v1/retraining/trigger",
        headers=headers,
        json={"trigger_reason": "Phase 10 labeled drift retraining"},
    )
    assert ret_resp.status_code == 201
    assert ret_resp.json()["status"] in ("COMPLETED", "REJECTED")
    assert ret_resp.json()["challenger_version_id"] is not None
    assert ret_resp.json()["comparison_summary"] is not None

    # 12. Verify monitoring history, alerts, transparent health scores, and PDF report
    overview = client.get("/api/v1/monitoring/overview", headers=headers)
    alerts = client.get("/api/v1/alerts", headers=headers)
    pdf = client.get("/api/v1/reports/pdf", headers=headers)
    assert overview.status_code == 200
    assert len(alerts.json()) >= 1
    assert pdf.status_code == 200 and pdf.content.startswith(b"%PDF-")
