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
def client_and_headers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Create isolated TestClient with authenticated user headers."""
    storage_root = tmp_path / "storage"
    storage_root.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(settings, "storage_dir", storage_root)
    monkeypatch.setattr(settings, "watchdog_enabled", False)

    engine = create_engine(
        f"sqlite:///{tmp_path / 'phase3.db'}",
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
                    "email": "ds@modelguard.ai",
                    "full_name": "Data Scientist",
                    "password": "password123",
                },
            )
            token = reg.json()["access_token"]
            yield client, {"Authorization": f"Bearer {token}"}, storage_root
    finally:
        app.dependency_overrides.clear()
        engine.dispose()


def test_dataset_upload_validation_errors(client_and_headers) -> None:
    """Reject non-CSV and empty uploads with 400 errors."""
    client, headers, _ = client_and_headers

    bad_ext = client.post(
        "/api/v1/datasets/upload",
        headers=headers,
        files={"file": ("data.txt", b"a,b\n1,2\n", "text/plain")},
        data={"name": "bad_ext"},
    )
    assert bad_ext.status_code == 400

    empty_csv = client.post(
        "/api/v1/datasets/upload",
        headers=headers,
        files={"file": ("empty.csv", b"", "text/csv")},
        data={"name": "empty_csv"},
    )
    assert empty_csv.status_code == 400


def test_complete_upload_inspection_target_and_preprocessing(client_and_headers) -> None:
    """Verify full Phase 3 inspection, target validation, preprocessing, splits, and training integration."""
    client, headers, storage_root = client_and_headers

    rng = np.random.default_rng(7)
    n = 60
    df = pd.DataFrame(
        {
            "income": np.concatenate([rng.normal(60000, 8000, n - 2), [450000.0, np.inf]]),
            "dti": np.concatenate([[np.nan, 0.25], rng.uniform(0.1, 0.6, n - 2)]),
            "segment": rng.choice(["prime", "standard", "subprime"], size=n),
            "unused_notes": ["note"] * n,
            "approved": ([0, 1] * (n // 2)),
        }
    )
    # Inject 3 duplicate rows
    df = pd.concat([df, df.iloc[:3]], ignore_index=True)

    buf = io.StringIO()
    df.to_csv(buf, index=False)

    # 1. Upload without assuming target upfront
    up = client.post(
        "/api/v1/datasets/upload",
        headers=headers,
        files={"file": ("loan_apps.csv", buf.getvalue().encode("utf-8"), "text/csv")},
        data={"name": "loan_apps"},
    )
    assert up.status_code == 201
    ds = up.json()
    dataset_id = ds["id"]
    assert ds["row_count"] == 63
    assert ds["duplicate_count"] == 3
    assert ds["invalid_value_count"] >= 1
    assert ds["preprocessing_status"] == "RAW"
    assert len(ds["preview_rows"]) == 15
    assert "outlier_summary" in ds["quality_report"]
    assert "descriptive_stats" in ds["quality_report"]

    # 2. Training before target selection must fail cleanly
    premature_train = client.post(
        "/api/v1/training/start",
        headers=headers,
        json={
            "dataset_id": dataset_id,
            "model_name": "Premature",
            "task_type": "classification",
            "algorithm": "RandomForestClassifier",
            "run_sync": True,
        },
    )
    assert premature_train.status_code == 400

    # 3. Target selection & validation (reject regression on string column; accept classification on approved)
    bad_target = client.post(
        f"/api/v1/datasets/{dataset_id}/target",
        headers=headers,
        json={"target_column": "segment", "task_type": "regression"},
    )
    assert bad_target.status_code == 400

    good_target = client.post(
        f"/api/v1/datasets/{dataset_id}/target",
        headers=headers,
        json={"target_column": "approved"},
    )
    assert good_target.status_code == 200
    assert good_target.json()["validation"]["task_type"] == "classification"

    # 4. Run leakage-free preprocessing with feature selection & train/val/test split
    prep = client.post(
        f"/api/v1/datasets/{dataset_id}/preprocess",
        headers=headers,
        json={
            "selected_features": ["income", "dti", "segment"],
            "remove_duplicates": True,
            "missing_numeric_strategy": "median",
            "missing_categorical_strategy": "most_frequent",
            "scaling_strategy": "robust",
            "encoding_strategy": "onehot",
            "outlier_strategy": "clip_iqr",
            "train_ratio": 0.70,
            "val_ratio": 0.15,
            "test_ratio": 0.15,
            "stratify": True,
        },
    )
    assert prep.status_code == 200
    prep_ds = prep.json()
    assert prep_ds["preprocessing_status"] == "PREPROCESSED"
    summary = prep_ds["preprocessing_summary"]
    assert summary["rows_before"] == 63
    assert summary["duplicates_removed"] == 3
    assert summary["rows_after"] == 60
    assert summary["inf_values_coerced"] == 1
    assert summary["dropped_features"] == ["unused_notes"]
    assert summary["stratified"] is True
    assert sum(summary["split_sizes"].values()) == 60

    # Verify saved split CSVs and preprocessor artifact on disk
    ds_dir = storage_root / "datasets" / "processed" / f"dataset_{dataset_id}"
    assert (ds_dir / "train.csv").exists()
    assert (ds_dir / "val.csv").exists()
    assert (ds_dir / "test.csv").exists()
    assert (ds_dir / "preprocessor.joblib").exists()

    # 5. Train model using the preprocessed splits
    train_ok = client.post(
        "/api/v1/training/start",
        headers=headers,
        json={
            "dataset_id": dataset_id,
            "model_name": "LoanApprovalRF",
            "task_type": "classification",
            "algorithm": "RandomForestClassifier",
            "hyperparameters": {"n_estimators": 25},
            "run_sync": True,
        },
    )
    assert train_ok.status_code == 202
    assert train_ok.json()["status"] == "COMPLETED"
