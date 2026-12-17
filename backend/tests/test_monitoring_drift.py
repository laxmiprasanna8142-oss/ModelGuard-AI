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
def mon_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Provide authenticated TestClient with isolated storage and database."""
    storage_root = tmp_path / "storage"
    storage_root.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(settings, "storage_dir", storage_root)
    monkeypatch.setattr(settings, "watchdog_enabled", False)

    engine = create_engine(
        f"sqlite:///{tmp_path / 'phase6.db'}",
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
                    "email": "monitor@modelguard.ai",
                    "full_name": "Drift Monitor",
                    "password": "password123",
                },
            )
            headers = {"Authorization": f"Bearer {reg.json()['access_token']}"}
            yield client, headers
    finally:
        app.dependency_overrides.clear()
        engine.dispose()


def _to_csv_bytes(df: pd.DataFrame) -> bytes:
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")


def test_drift_detection_vs_performance_monitoring_separation(mon_client) -> None:
    """Verify unshifted vs deliberately drifted data, missing changes, prediction drift, and label-strict performance."""
    client, headers = mon_client

    rng = np.random.default_rng(77)
    n = 120
    income = rng.normal(70000, 6000, n)
    dti = rng.uniform(0.15, 0.35, n)
    segment = rng.choice(["prime", "standard"], p=[0.7, 0.3], size=n)
    target = ((income < 66000) | (dti > 0.28)).astype(int)
    ref_df = pd.DataFrame(
        {
            "income": np.round(income, 2),
            "dti": np.round(dti, 4),
            "segment": segment,
            "default_flag": target,
        }
    )

    ds_id = client.post(
        "/api/v1/datasets/upload",
        headers=headers,
        files={"file": ("ref.csv", _to_csv_bytes(ref_df), "text/csv")},
        data={"name": "credit_ref", "target_column": "default_flag"},
    ).json()["id"]

    v_id = client.post(
        "/api/v1/training/start",
        headers=headers,
        json={
            "dataset_id": ds_id,
            "model_name": "CreditDriftModel",
            "algorithm": "RandomForestClassifier",
            "hyperparameters": {"n_estimators": 30},
            "run_sync": True,
        },
    ).json()["model_version_id"]

    client.post(
        "/api/v1/deployments/deploy",
        headers=headers,
        json={"model_version_id": v_id},
    )

    # 1. Upload unshifted UNLABELED incoming CSV batch
    unshifted_df = pd.DataFrame(
        {
            "income": np.round(rng.normal(70000, 6000, 40), 2),
            "dti": np.round(rng.uniform(0.15, 0.35, 40), 4),
            "segment": rng.choice(["prime", "standard"], p=[0.7, 0.3], size=40),
        }
    )
    ingest_ok = client.post(
        "/api/v1/monitoring/incoming/upload",
        headers=headers,
        files={"file": ("unshifted.csv", _to_csv_bytes(unshifted_df), "text/csv")},
    )
    assert ingest_ok.status_code == 201
    assert ingest_ok.json()["rows_ingested"] == 40
    assert ingest_ok.json()["labeled_rows"] == 0

    # Check data source separation
    sources = client.get("/api/v1/monitoring/data-sources", headers=headers)
    assert sources.status_code == 200
    assert sources.json()["reference_dataset"]["row_count"] == 120
    assert sources.json()["incoming_production_data"]["total_records"] == 40
    assert sources.json()["incoming_production_data"]["unlabeled_records"] == 40

    # Drift check on unshifted unlabeled data -> no drift, performance pending labels
    drift_clean = client.post(
        "/api/v1/monitoring/drift/run",
        headers=headers,
        json={"model_version_id": v_id, "window_size": 40},
    )
    assert drift_clean.status_code == 201
    clean_data = drift_clean.json()
    assert clean_data["dataset_drift_detected"] is False
    assert clean_data["performance_summary"]["status"] == "UNAVAILABLE_NO_LABELS"
    assert clean_data["performance_summary"]["performance_degraded"] is False

    # 2. Upload deliberately DRIFTED UNLABELED batch (shifted numeric + shifted categorical + missing values)
    drifted_income = np.round(rng.normal(25000, 4000, 50), 2)
    drifted_income[:10] = np.nan
    drifted_df = pd.DataFrame(
        {
            "income": drifted_income,
            "dti": np.round(rng.uniform(0.70, 0.98, 50), 4),
            "segment": ["subprime"] * 50,
        }
    )
    client.post(
        "/api/v1/monitoring/incoming/upload",
        headers=headers,
        files={"file": ("drifted.csv", _to_csv_bytes(drifted_df), "text/csv")},
    )

    drift_bad = client.post(
        "/api/v1/monitoring/drift/run",
        headers=headers,
        json={"model_version_id": v_id, "window_size": 50},
    )
    assert drift_bad.status_code == 201
    bad_data = drift_bad.json()
    assert bad_data["dataset_drift_detected"] is True
    assert bad_data["max_psi"] > 0.25
    assert "income" in bad_data["affected_features"]
    assert "dti" in bad_data["affected_features"]
    assert bad_data["missing_value_changes"]["overall_delta_pct"] > 0
    assert bad_data["prediction_drift"]["available"] is True
    assert "income" in bad_data["feature_distributions"]
    # CRITICAL RULE: Drift detected without labels MUST NOT fabricate a performance drop
    assert bad_data["performance_summary"]["status"] == "UNAVAILABLE_NO_LABELS"
    assert bad_data["performance_summary"]["performance_degraded"] is False

    # Explicit performance run without labels returns UNAVAILABLE_NO_LABELS cleanly
    perf_unavail = client.post(
        "/api/v1/monitoring/performance/run",
        headers=headers,
        json={"model_version_id": v_id, "window_size": 50},
    )
    assert perf_unavail.status_code == 201
    assert perf_unavail.json()["performance_status"] == "UNAVAILABLE_NO_LABELS"
    assert perf_unavail.json()["live_metrics"] is None
    assert perf_unavail.json()["performance_degraded"] is False

    # 3. Upload labeled degraded batch (inverted labels) -> real performance degradation detected
    degraded_df = pd.DataFrame(
        {
            "income": np.round(rng.normal(75000, 3000, 25), 2),
            "dti": np.round(rng.uniform(0.15, 0.22, 25), 4),
            "segment": ["prime"] * 25,
            "default_flag": [1] * 25,  # Inverted against model predicting 0
        }
    )
    ingest_labeled = client.post(
        "/api/v1/monitoring/incoming/upload",
        headers=headers,
        files={"file": ("degraded_labeled.csv", _to_csv_bytes(degraded_df), "text/csv")},
    )
    assert ingest_labeled.json()["labeled_rows"] == 25

    perf_avail = client.post(
        "/api/v1/monitoring/performance/run",
        headers=headers,
        json={"model_version_id": v_id, "window_size": 25},
    )
    assert perf_avail.status_code == 201
    perf_json = perf_avail.json()
    assert perf_json["performance_status"] == "AVAILABLE"
    assert perf_json["performance_degraded"] is True
    for metric_key in ("accuracy", "precision", "recall", "f1_score"):
        assert metric_key in perf_json["live_metrics"]

    # 4. Also verify simulated incoming stream endpoint works cleanly
    sim_resp = client.post(
        "/api/v1/monitoring/incoming/simulate",
        headers=headers,
        json={"model_version_id": v_id, "n_samples": 20, "drift_intensity": "moderate", "include_labels": False},
    )
    assert sim_resp.status_code == 201
    assert sim_resp.json()["simulated"] is True
    assert sim_resp.json()["rows_ingested"] == 20
