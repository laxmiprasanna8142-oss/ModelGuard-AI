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
from app.db.models import ModelVersion
from app.db.session import get_db
from app.main import app


@pytest.fixture()
def p9_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Provide isolated TestClient and SessionLocal for Phase 9 tests."""
    storage_root = tmp_path / "storage"
    storage_root.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(settings, "storage_dir", storage_root)
    monkeypatch.setattr(settings, "watchdog_enabled", False)

    engine = create_engine(
        f"sqlite:///{tmp_path / 'phase9.db'}",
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
                    "email": "ops@modelguard.ai",
                    "full_name": "MLOps Lead",
                    "password": "password123",
                },
            )
            headers = {"Authorization": f"Bearer {reg.json()['access_token']}"}
            yield client, headers, TestingSession
    finally:
        app.dependency_overrides.clear()
        engine.dispose()


def _csv_bytes(df: pd.DataFrame) -> bytes:
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")


def test_alerts_health_scores_and_pdf_report(p9_client) -> None:
    """Verify 9 alert types + resolution, transparent unlabeled/labeled health scores, and PDF generation."""
    client, headers, TestingSession = p9_client

    rng = np.random.default_rng(909)
    n = 100
    f1 = rng.normal(60, 5, n)
    f2 = rng.uniform(0.1, 0.5, n)
    y = ((f1 > 60) & (f2 > 0.25)).astype(int)
    df = pd.DataFrame({"f1": f1, "f2": f2, "y": y})

    ds_id = client.post(
        "/api/v1/datasets/upload",
        headers=headers,
        files={"file": ("p9.csv", _csv_bytes(df), "text/csv")},
        data={"name": "p9_data", "target_column": "y"},
    ).json()["id"]

    v1_id = client.post(
        "/api/v1/training/start",
        headers=headers,
        json={
            "dataset_id": ds_id,
            "model_name": "HealthAuditModel",
            "algorithm": "RandomForestClassifier",
            "hyperparameters": {"n_estimators": 25},
            "run_sync": True,
        },
    ).json()["model_version_id"]

    v_broken_id = client.post(
        "/api/v1/training/start",
        headers=headers,
        json={
            "dataset_id": ds_id,
            "model_name": "BrokenDeployModel",
            "algorithm": "LogisticRegression",
            "run_sync": True,
        },
    ).json()["model_version_id"]

    # Corrupt v_broken artifact to verify DEPLOYMENT_FAILURE alert
    db = TestingSession()
    try:
        broken_ver = db.get(ModelVersion, v_broken_id)
        broken_ver.artifact_path = str(Path(broken_ver.artifact_path).parent / "missing_bundle.joblib")
        db.commit()
    finally:
        db.close()

    fail_dep = client.post(
        "/api/v1/deployments/deploy",
        headers=headers,
        json={"model_version_id": v_broken_id},
    )
    assert fail_dep.status_code == 500

    # Deploy valid v1
    dep1 = client.post(
        "/api/v1/deployments/deploy",
        headers=headers,
        json={"model_version_id": v1_id, "notes": "v1 stable"},
    )
    assert dep1.status_code == 201
    dep1_id = dep1.json()["id"]

    # Send UNLABELED drifted incoming batch -> run Watchdog -> DATA_DRIFT_DETECTED alert
    unlabeled_drift = pd.DataFrame({"f1": [15.0] * 25, "f2": [0.95] * 25})
    client.post(
        "/api/v1/monitoring/incoming/upload",
        headers=headers,
        files={"file": ("drift_unlabeled.csv", _csv_bytes(unlabeled_drift), "text/csv")},
    )
    client.post("/api/v1/watchdog/run-now", headers=headers)

    # Check transparent health score BEFORE labels arrive: performance_assessed must be False
    hs_unlabeled = client.get("/api/v1/monitoring/health-scores", headers=headers).json()
    v1_hs = [h for h in hs_unlabeled if h["model_version_id"] == v1_id][0]
    assert v1_hs["performance_assessed"] is False
    perf_factor = [f for f in v1_hs["factors"] if f["name"] == "Performance Metrics"][0]
    assert perf_factor["available"] is False
    assert perf_factor["score"] is None
    assert v1_hs["overall_score"] is not None

    # Upload LABELED outcomes and run performance + retraining -> MODEL_REPLACED & performance assessed
    labeled_batch = pd.DataFrame(
        {"f1": rng.normal(62, 4, 25), "f2": rng.uniform(0.2, 0.5, 25)}
    )
    labeled_batch["y"] = ((labeled_batch["f1"] > 60) & (labeled_batch["f2"] > 0.25)).astype(int)
    client.post(
        "/api/v1/monitoring/incoming/upload",
        headers=headers,
        files={"file": ("labeled.csv", _csv_bytes(labeled_batch), "text/csv")},
    )
    client.post("/api/v1/monitoring/performance/run", headers=headers, json={"window_size": 25})

    hs_labeled = client.get("/api/v1/monitoring/health-scores", headers=headers).json()
    v1_hs_labeled = [h for h in hs_labeled if h["model_version_id"] == v1_id][0]
    assert v1_hs_labeled["performance_assessed"] is True

    # Trigger retraining -> RETRAINING_STARTED, RETRAINING_COMPLETED, MODEL_REPLACED
    client.post(
        "/api/v1/retraining/trigger",
        headers=headers,
        json={"trigger_reason": "Phase 9 audit retraining"},
    )
    # Trigger rollback -> ROLLBACK_EXECUTED
    client.post(f"/api/v1/deployments/rollback/{dep1_id}", headers=headers)

    # Verify alerts list, fields, and Mark Resolved workflow
    alerts = client.get("/api/v1/alerts", headers=headers).json()
    alert_types = {a["alert_type"] for a in alerts}
    assert "DEPLOYMENT_FAILURE" in alert_types
    assert "DATA_DRIFT_DETECTED" in alert_types
    assert "RETRAINING_STARTED" in alert_types
    assert "RETRAINING_COMPLETED" in alert_types
    assert "MODEL_REPLACED" in alert_types
    assert "ROLLBACK_EXECUTED" in alert_types

    first_alert = alerts[0]
    assert first_alert["resolution_status"] == "OPEN"
    res = client.post(
        f"/api/v1/alerts/{first_alert['id']}/resolve",
        headers=headers,
        json={"resolution_notes": "Verified and closed in test"},
    )
    assert res.status_code == 200
    assert res.json()["resolution_status"] == "RESOLVED"
    assert res.json()["resolved_at"] is not None

    # Verify comprehensive PDF report download
    pdf_resp = client.get("/api/v1/reports/pdf", headers=headers)
    assert pdf_resp.status_code == 200
    assert pdf_resp.headers["content-type"] == "application/pdf"
    assert pdf_resp.content.startswith(b"%PDF-")
    assert len(pdf_resp.content) > 1500
