import hashlib
import io
from pathlib import Path

from fastapi.testclient import TestClient
import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.core.config import settings
from app.db.base import Base
import app.db.models  # noqa: F401
from app.db.session import get_db
from app.main import app
from app.services import training_service


class _MaliciousPicklePayload:
    def __reduce__(self):
        import os

        return (os.system, ("echo SHOULD_NEVER_EXECUTE",))


def _csv_bytes(df: pd.DataFrame) -> bytes:
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")


@pytest.fixture()
def lifecycle_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Provide isolated SQLite database + TestClient factory supporting restart persistence test."""
    storage_root = tmp_path / "storage"
    storage_root.mkdir(parents=True, exist_ok=True)
    db_file = tmp_path / "lifecycle.db"
    monkeypatch.setattr(settings, "storage_dir", storage_root)
    monkeypatch.setattr(settings, "watchdog_enabled", False)

    def make_engine_and_session():
        eng = create_engine(
            f"sqlite:///{db_file}",
            connect_args={"check_same_thread": False},
            future=True,
        )
        Base.metadata.create_all(bind=eng)
        sess_factory = sessionmaker(
            bind=eng, autocommit=False, autoflush=False, expire_on_commit=False
        )
        return eng, sess_factory

    eng1, sf1 = make_engine_and_session()
    monkeypatch.setattr(training_service, "SessionLocal", sf1)

    def override_db1():
        db = sf1()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_db1
    try:
        with TestClient(app) as client:
            reg = client.post(
                "/api/v1/auth/register",
                json={
                    "email": "architect@modelguard.ai",
                    "full_name": "ML Architect",
                    "password": "StrongPassword!2026",
                    "role": "ml_engineer",
                },
            )
            assert reg.status_code == 201
            headers = {"Authorization": f"Bearer {reg.json()['access_token']}"}
            yield client, headers, storage_root, tmp_path, eng1, make_engine_and_session
    finally:
        app.dependency_overrides.clear()
        eng1.dispose()


def test_tests_1_to_14_complete_ml_lifecycle(lifecycle_env, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Tests 1-14: training, secure import, unified deployment/predictions, KS/Chi2/OOD/confidence, retraining, promotion/rejection, rollback, and restart."""
    client, headers, storage_root, tmp_path, eng1, make_engine_and_session = lifecycle_env

    # ---- TEST 1 + TIME-BASED SPLIT: Upload dataset & train classification model (async background stages & logs) ----
    rng = np.random.default_rng(101)
    n = 120
    dates = pd.date_range("2025-01-01", periods=n, freq="D").astype(str)
    income = rng.normal(72000, 6500, n)
    dti = rng.uniform(0.15, 0.36, n)
    segment = rng.choice(["prime", "standard"], p=[0.65, 0.35], size=n)
    approved = ((income > 68000) & (dti < 0.31)).astype(int)

    cls_df = pd.DataFrame(
        {
            "event_time": dates,
            "income": np.round(income, 2),
            "dti": np.round(dti, 4),
            "segment": segment,
            "approved": approved,
        }
    )
    up_cls = client.post(
        "/api/v1/datasets/upload",
        headers=headers,
        files={"file": ("cls_time.csv", _csv_bytes(cls_df), "text/csv")},
        data={"name": "credit_lifecycle", "target_column": "approved"},
    )
    assert up_cls.status_code == 201
    cls_ds_id = up_cls.json()["id"]

    prep_cls = client.post(
        f"/api/v1/datasets/{cls_ds_id}/preprocess",
        headers=headers,
        json={
            "target_column": "approved",
            "selected_features": ["income", "dti", "segment"],
            "split_strategy": "time_based",
            "time_column": "event_time",
            "train_ratio": 0.70,
            "val_ratio": 0.15,
            "test_ratio": 0.15,
        },
    )
    assert prep_cls.status_code == 200
    assert prep_cls.json()["preprocessing_summary"]["split_strategy_used"] == "time_based"
    assert prep_cls.json()["preprocessing_summary"]["time_column_used"] == "event_time"

    # Non-blocking training job creates stages & logs
    async_job = client.post(
        "/api/v1/training/start",
        headers=headers,
        json={
            "dataset_id": cls_ds_id,
            "model_name": "CreditLifecycleCls",
            "algorithm": "RandomForestClassifier",
            "hyperparameters": {"n_estimators": 30},
            "run_sync": False,
        },
    )
    assert async_job.status_code == 202
    job_id = async_job.json()["id"]
    job_detail = client.get(f"/api/v1/training/{job_id}", headers=headers).json()
    assert job_detail["status"] == "COMPLETED"
    assert job_detail["stage"] == "COMPLETED"
    assert len(job_detail["logs"]) >= 4
    trained_cls_v1 = job_detail["model_version_id"]
    trained_cls_model_id = job_detail["model_id"]

    # ---- TEST 2: Upload dataset & train regression model ----
    sq_ft = rng.uniform(900, 3200, n)
    rooms = rng.integers(2, 7, n)
    price = 125.0 * sq_ft + 14000.0 * rooms + rng.normal(0, 4000, n)
    reg_df = pd.DataFrame({"sq_ft": sq_ft, "rooms": rooms, "price": np.round(price, 2)})
    reg_ds_id = client.post(
        "/api/v1/datasets/upload",
        headers=headers,
        files={"file": ("reg.csv", _csv_bytes(reg_df), "text/csv")},
        data={"name": "housing_reg", "target_column": "price"},
    ).json()["id"]

    reg_job = client.post(
        "/api/v1/training/start",
        headers=headers,
        json={
            "dataset_id": reg_ds_id,
            "model_name": "HousingReg",
            "algorithm": "RandomForestRegressor",
            "hyperparameters": {"n_estimators": 25},
            "run_sync": True,
        },
    )
    assert reg_job.status_code == 202
    reg_v_id = reg_job.json()["model_version_id"]

    # ---- TEST 3: Multi-algorithm comparison ----
    comp = client.post(
        "/api/v1/training/compare",
        headers=headers,
        json={
            "dataset_id": cls_ds_id,
            "model_name": "CreditBench",
            "algorithms": ["LogisticRegression", "RandomForestClassifier"],
            "hyperparameters_by_algorithm": {"RandomForestClassifier": {"n_estimators": 20}},
        },
    )
    assert comp.status_code == 201
    assert len(comp.json()["candidates"]) == 2
    assert comp.json()["best_version"]["origin"] == "TRAINED"

    # ---- TEST 4: Security rejections + valid Import Existing Model ----
    # 4a. Reject malicious pickle payload BEFORE deserialization
    bad_joblib = tmp_path / "malicious.joblib"
    joblib.dump(_MaliciousPicklePayload(), bad_joblib)
    bad_resp = client.post(
        "/api/v1/models/import",
        headers=headers,
        files={"file": ("malicious.joblib", bad_joblib.read_bytes(), "application/octet-stream")},
        data={
            "model_name": "BadModel",
            "algorithm": "RandomForestClassifier",
            "task_type": "classification",
            "expected_features": "income,dti",
            "sample_input_json": '{"income": 70000, "dti": 0.2}',
        },
    )
    assert bad_resp.status_code == 400
    assert "Blocked unsafe serialized symbol" in bad_resp.json()["detail"]

    # 4b. Reject bare estimator without preprocessing step & reject .onnx with clear extension notice
    bare_est = RandomForestClassifier(n_estimators=5, random_state=42).fit([[1, 2], [3, 4]], [0, 1])
    bare_path = tmp_path / "bare.joblib"
    joblib.dump(bare_est, bare_path)
    bare_resp = client.post(
        "/api/v1/models/import",
        headers=headers,
        files={"file": ("bare.joblib", bare_path.read_bytes(), "application/octet-stream")},
        data={
            "model_name": "BareEstimator",
            "algorithm": "RandomForestClassifier",
            "task_type": "classification",
            "expected_features": "f1,f2",
            "sample_input_json": '{"f1": 1, "f2": 2}',
        },
    )
    assert bare_resp.status_code == 400

    onnx_resp = client.post(
        "/api/v1/models/import",
        headers=headers,
        files={"file": ("model.onnx", b"onnx_bytes", "application/octet-stream")},
        data={
            "model_name": "OnnxFuture",
            "algorithm": "RandomForestClassifier",
            "task_type": "classification",
            "expected_features": "f1",
            "sample_input_json": '{"f1": 1}',
        },
    )
    assert onnx_resp.status_code == 400
    assert "ONNX" in onnx_resp.json()["detail"]

    # 4c. Valid Scikit-learn Pipeline import (without evaluation metrics -> NOT fabricated)
    ext_pre = ColumnTransformer(
        [
            ("num", Pipeline([("imp", SimpleImputer()), ("sc", StandardScaler())]), ["income", "dti"]),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["segment"]),
        ]
    )
    ext_pipe = Pipeline(
        [("preprocessor", ext_pre), ("model", RandomForestClassifier(n_estimators=20, random_state=7))]
    ).fit(cls_df[["income", "dti", "segment"]], cls_df["approved"])
    ext_path = tmp_path / "external_credit.joblib"
    joblib.dump(ext_pipe, ext_path)
    ext_bytes = ext_path.read_bytes()
    ext_sha = hashlib.sha256(ext_bytes).hexdigest()

    # Checksum mismatch must fail
    mismatch_resp = client.post(
        "/api/v1/models/import",
        headers=headers,
        files={"file": ("external_credit.joblib", ext_bytes, "application/octet-stream")},
        data={
            "model_name": "ImportedCreditRF",
            "algorithm": "RandomForestClassifier",
            "task_type": "classification",
            "expected_features": "income, dti, segment",
            "sample_input_json": '{"income": 71000, "dti": 0.22, "segment": "prime"}',
            "expected_checksum": "0" * 64,
        },
    )
    assert mismatch_resp.status_code == 400
    assert "checksum" in mismatch_resp.json()["detail"].lower()

    imp_resp = client.post(
        "/api/v1/models/import",
        headers=headers,
        files={"file": ("external_credit.joblib", ext_bytes, "application/octet-stream")},
        data={
            "model_name": "ImportedCreditRF",
            "description": "Pretrained risk pipeline",
            "algorithm": "RandomForestClassifier",
            "task_type": "classification",
            "expected_features": "income, dti, segment",
            "numeric_features": "income, dti",
            "categorical_features": "segment",
            "target_column": "approved",
            "dataset_name": "external_archive_2025",
            "expected_checksum": ext_sha,
            "sample_input_json": '{"income": 71000, "dti": 0.22, "segment": "prime"}',
        },
    )
    assert imp_resp.status_code == 201
    imp_ver = imp_resp.json()
    assert imp_ver["origin"] == "IMPORTED"
    assert imp_ver["primary_metric_value"] is None
    assert imp_ver["metrics"] == {}
    assert imp_ver["import_metadata"]["validation_checks"]["safe_deserialization"] is True
    assert imp_ver["import_metadata"]["validation_checks"]["smoke_prediction_passed"] is True
    imported_v_id = imp_ver["id"]

    # Unified registry shows both TRAINED and IMPORTED
    imported_list = client.get("/api/v1/models/versions?origin=IMPORTED", headers=headers).json()
    assert any(v["id"] == imported_v_id for v in imported_list)

    # ---- TEST 5 & 6: Deploy BOTH trained model and imported model & execute predictions ----
    dep_reg = client.post("/api/v1/deployments/deploy", headers=headers, json={"model_version_id": reg_v_id})
    assert dep_reg.status_code == 201
    pred_reg = client.post(
        "/api/v1/predictions/predict",
        headers=headers,
        json={"model_version_id": reg_v_id, "features": {"sq_ft": 2000.0, "rooms": 4}},
    )
    assert pred_reg.status_code == 200
    assert pred_reg.json()["prediction_confidence"] is None  # Strictly NO fabricated confidence for regression

    dep_imp = client.post("/api/v1/deployments/deploy", headers=headers, json={"model_version_id": imported_v_id})
    assert dep_imp.status_code == 201
    pred_imp = client.post(
        "/api/v1/predictions/predict",
        headers=headers,
        json={"model_version_id": imported_v_id, "features": {"income": 74000.0, "dti": 0.20, "segment": "prime"}},
    )
    assert pred_imp.status_code == 200
    assert pred_imp.json()["model_version_id"] == imported_v_id
    assert pred_imp.json()["prediction_confidence"] is not None

    batch_imp = client.post(
        "/api/v1/predictions/predict/batch",
        headers=headers,
        json={
            "model_version_id": imported_v_id,
            "records": [
                {"income": 76000.0, "dti": 0.18, "segment": "prime"},
                {"income": 51000.0, "dti": 0.42, "segment": "standard"},
            ],
        },
    )
    assert batch_imp.status_code == 200
    assert len(batch_imp.json()) == 2
    assert all(r["model_version_id"] == imported_v_id for r in batch_imp.json())

    dep_cls = client.post("/api/v1/deployments/deploy", headers=headers, json={"model_version_id": trained_cls_v1})
    assert dep_cls.status_code == 201
    cls_dep_id = dep_cls.json()["id"]

    # ---- TEST 8: Unusual sample / IsolationForest OOD + Schema Invalid event recording ----
    bad_schema_pred = client.post(
        "/api/v1/predictions/predict",
        headers=headers,
        json={"model_version_id": trained_cls_v1, "features": {"income": 70000}},
    )
    assert bad_schema_pred.status_code == 400

    ood_pred = client.post(
        "/api/v1/predictions/predict",
        headers=headers,
        json={
            "model_version_id": trained_cls_v1,
            "features": {"income": 950000.0, "dti": 4.5, "segment": "alien_tier"},
        },
    )
    assert ood_pred.status_code == 200
    assert ood_pred.json()["is_ood"] is True
    assert ood_pred.json()["detection_status"] == "Out-of-Distribution"

    # Single OOD sample alone must NEVER trigger automatic retraining (Watchdog or Retraining)
    wd_after_single_ood = client.post("/api/v1/watchdog/run-now", headers=headers)
    assert wd_after_single_ood.status_code == 200
    assert "Retrained" not in wd_after_single_ood.json()["action_taken"]

    # ---- TEST 7 & TEST 13: Unlabeled drifted batch -> Drift detected + KS/Chi2 stats + NO fabricated accuracy & PENDING_LABELED_DATA ----
    drifted_unlabeled = pd.DataFrame(
        {
            "income": np.round(rng.normal(24000, 3500, 30), 2),
            "dti": np.round(rng.uniform(0.75, 0.96, 30), 4),
            "segment": ["subprime"] * 30,
        }
    )
    client.post(
        "/api/v1/monitoring/incoming/upload",
        headers=headers,
        files={"file": ("drifted_unlabeled.csv", _csv_bytes(drifted_unlabeled), "text/csv")},
        data={"model_version_id": str(trained_cls_v1)},
    )
    drift_resp = client.post(
        "/api/v1/monitoring/drift/run",
        headers=headers,
        json={"model_version_id": trained_cls_v1, "window_size": 40},
    )
    assert drift_resp.status_code == 201
    drift_data = drift_resp.json()
    assert drift_data["dataset_drift_detected"] is True
    assert "statistical_tests" in drift_data["evidently_summary"]
    assert drift_data["evidently_summary"]["statistical_tests"]["income"]["test"] == "ks_2samp"
    assert drift_data["evidently_summary"]["statistical_tests"]["segment"]["test"] == "chi_square"
    assert drift_data["performance_summary"]["status"] == "UNAVAILABLE_NO_LABELS"
    assert drift_data["performance_summary"]["live_metric_value"] is None

    events = client.get(
        f"/api/v1/monitoring/unexpected-events?model_version_id={trained_cls_v1}",
        headers=headers,
    ).json()
    event_statuses = {ev["event_status"] for ev in events}
    assert {"Schema Invalid", "Out-of-Distribution", "Data Drift Detected", "Awaiting Actual Labels"}.issubset(
        event_statuses
    )

    pend_retrain = client.post(
        "/api/v1/retraining/trigger",
        headers=headers,
        json={"model_id": trained_cls_model_id, "trigger_reason": "Unlabeled drift check"},
    )
    assert pend_retrain.status_code == 201
    assert pend_retrain.json()["status"] == "PENDING_LABELED_DATA"

    # ---- TEST 9, 10, 11, 12: Labeled data retraining -> Champion-Challenger rejection, promotion, & rollback ----
    labeled_prod = pd.DataFrame(
        {
            "income": np.round(rng.normal(24000, 3500, 30), 2),
            "dti": np.round(rng.uniform(0.60, 0.92, 30), 4),
            "segment": rng.choice(["prime", "standard"], size=30),
        }
    )
    labeled_prod["approved"] = ((labeled_prod["income"] > 23500) & (labeled_prod["dti"] < 0.78)).astype(int)
    client.post(
        "/api/v1/monitoring/incoming/upload",
        headers=headers,
        files={"file": ("labeled_prod.csv", _csv_bytes(labeled_prod), "text/csv")},
        data={"model_version_id": str(trained_cls_v1)},
    )

    # 11a. Reject Challenger with high delta threshold (0.45)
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
            "min_improvement_delta": 0.45,
        },
    )
    rej_job = client.post(
        "/api/v1/retraining/trigger",
        headers=headers,
        json={"model_id": trained_cls_model_id, "trigger_reason": "Strict gate rejection test"},
    )
    assert rej_job.status_code == 201
    assert rej_job.json()["status"] == "REJECTED"
    assert rej_job.json()["promoted"] is False
    assert rej_job.json()["comparison_summary"]["data_info"]["leakage_free_holdout"] is True

    # 11b. Promote Challenger with realistic improvement delta (-0.02)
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
            "min_improvement_delta": -0.02,
        },
    )
    promo_job = client.post(
        "/api/v1/retraining/trigger",
        headers=headers,
        json={"model_id": trained_cls_model_id, "trigger_reason": "Self-healing promotion test"},
    )
    assert promo_job.status_code == 201
    assert promo_job.json()["status"] == "COMPLETED"
    assert promo_job.json()["promoted"] is True
    challenger_v_id = promo_job.json()["challenger_version_id"]

    # 12. Rollback to Champion cls_dep_id
    rb = client.post(f"/api/v1/deployments/rollback/{cls_dep_id}", headers=headers)
    assert rb.status_code == 200
    assert rb.json()["model_version_id"] == trained_cls_v1
    assert challenger_v_id != trained_cls_v1

    # ---- TEST 14: Simulate application restart & verify persistence ----
    app.dependency_overrides.clear()
    eng1.dispose()
    eng2, sf2 = make_engine_and_session()
    monkeypatch.setattr(training_service, "SessionLocal", sf2)

    def override_db2():
        db = sf2()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_db2
    try:
        with TestClient(app) as client2:
            login = client2.post(
                "/api/v1/auth/login",
                json={"email": "architect@modelguard.ai", "password": "StrongPassword!2026"},
            )
            assert login.status_code == 200
            h2 = {"Authorization": f"Bearer {login.json()['access_token']}"}
            persisted_versions = client2.get("/api/v1/models/versions", headers=h2).json()
            assert any(v["origin"] == "IMPORTED" for v in persisted_versions)
            assert any(v["origin"] == "TRAINED" for v in persisted_versions)
            persisted_events = client2.get("/api/v1/monitoring/unexpected-events", headers=h2).json()
            assert len(persisted_events) >= 4
            persisted_jobs = client2.get("/api/v1/training", headers=h2).json()
            assert any(j["stage"] == "COMPLETED" and len(j["logs"]) >= 4 for j in persisted_jobs)
    finally:
        app.dependency_overrides.clear()
        eng2.dispose()
