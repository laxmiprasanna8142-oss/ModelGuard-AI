from datetime import datetime, timezone
from typing import Any

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    JSON,
    String,
    Text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base


JSONType = JSON().with_variant(JSONB, "postgresql")


def utc_now() -> datetime:
    """Return current UTC timestamp."""
    return datetime.now(timezone.utc)


class User(Base):
    """Platform user account for authentication and audit attribution."""

    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    email: Mapped[str] = mapped_column(String(255), unique=True, nullable=False, index=True)
    full_name: Mapped[str] = mapped_column(String(255), nullable=False)
    hashed_password: Mapped[str] = mapped_column(Text, nullable=False)
    role: Mapped[str] = mapped_column(String(50), default="ml_engineer", nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )


class Dataset(Base):
    """Uploaded dataset metadata and reference split location."""

    __tablename__ = "datasets"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    file_path: Mapped[str] = mapped_column(Text, nullable=False)
    reference_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    train_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    val_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    test_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    preprocessor_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    target_column: Mapped[str | None] = mapped_column(String(255), nullable=True)
    task_type: Mapped[str | None] = mapped_column(String(50), nullable=True)
    row_count: Mapped[int] = mapped_column(Integer, nullable=False)
    feature_count: Mapped[int] = mapped_column(Integer, nullable=False)
    missing_rate: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    duplicate_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    invalid_value_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    preview_rows: Mapped[list[dict[str, Any]]] = mapped_column(
        JSONType, default=list, nullable=False
    )
    quality_report: Mapped[dict[str, Any]] = mapped_column(
        JSONType, default=dict, nullable=False
    )
    preprocessing_status: Mapped[str] = mapped_column(
        String(32), default="RAW", nullable=False
    )
    preprocessing_config: Mapped[dict[str, Any] | None] = mapped_column(
        JSONType, nullable=True
    )
    preprocessing_summary: Mapped[dict[str, Any] | None] = mapped_column(
        JSONType, nullable=True
    )
    uploaded_by: Mapped[int | None] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )

    columns: Mapped[list["DatasetColumn"]] = relationship(
        back_populates="dataset", cascade="all, delete-orphan"
    )
    ml_models: Mapped[list["MLModel"]] = relationship(
        back_populates="dataset", cascade="all, delete-orphan"
    )


class DatasetColumn(Base):
    """Per-column inferred dtype, role, and summary statistics for a dataset."""

    __tablename__ = "dataset_columns"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    dataset_id: Mapped[int] = mapped_column(
        ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False, index=True
    )
    column_name: Mapped[str] = mapped_column(String(255), nullable=False)
    dtype: Mapped[str] = mapped_column(String(64), nullable=False)
    role: Mapped[str] = mapped_column(String(32), nullable=False)
    missing_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    unique_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    stats: Mapped[dict[str, Any]] = mapped_column(JSONType, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )

    dataset: Mapped["Dataset"] = relationship(back_populates="columns")


class MLModel(Base):
    """Logical machine learning model family grouping versioned artifacts."""

    __tablename__ = "ml_models"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    dataset_id: Mapped[int | None] = mapped_column(
        ForeignKey("datasets.id", ondelete="SET NULL"), nullable=True, index=True
    )
    origin: Mapped[str] = mapped_column(String(20), default="TRAINED", nullable=False, index=True)
    task_type: Mapped[str] = mapped_column(String(50), nullable=False)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_by: Mapped[int | None] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )

    dataset: Mapped["Dataset | None"] = relationship(back_populates="ml_models")
    versions: Mapped[list["ModelVersion"]] = relationship(
        back_populates="ml_model", cascade="all, delete-orphan"
    )


class ModelVersion(Base):
    """Specific trained or imported version of an MLModel with evaluation metrics and Joblib path."""

    __tablename__ = "model_versions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    model_id: Mapped[int] = mapped_column(
        ForeignKey("ml_models.id", ondelete="CASCADE"), nullable=False, index=True
    )
    dataset_id: Mapped[int | None] = mapped_column(
        ForeignKey("datasets.id", ondelete="SET NULL"), nullable=True, index=True
    )
    origin: Mapped[str] = mapped_column(String(20), default="TRAINED", nullable=False, index=True)
    version_number: Mapped[int] = mapped_column(Integer, nullable=False)
    version_tag: Mapped[str] = mapped_column(String(50), nullable=False, index=True)
    algorithm: Mapped[str] = mapped_column(String(100), nullable=False)
    task_type: Mapped[str] = mapped_column(String(50), nullable=False)
    framework: Mapped[str] = mapped_column(String(64), default="scikit-learn", nullable=False)
    framework_version: Mapped[str | None] = mapped_column(String(64), nullable=True)
    dependency_versions: Mapped[dict[str, Any]] = mapped_column(
        JSONType, default=dict, nullable=False
    )
    import_metadata: Mapped[dict[str, Any]] = mapped_column(
        JSONType, default=dict, nullable=False
    )
    hyperparameters: Mapped[dict[str, Any]] = mapped_column(JSONType, default=dict)
    metrics: Mapped[dict[str, Any]] = mapped_column(JSONType, default=dict)
    primary_metric_name: Mapped[str] = mapped_column(String(100), default="not_provided", nullable=False)
    primary_metric_value: Mapped[float | None] = mapped_column(Float, nullable=True)
    training_duration_ms: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    feature_columns: Mapped[list[str]] = mapped_column(JSONType, default=list, nullable=False)
    target_column: Mapped[str | None] = mapped_column(String(255), nullable=True)
    feature_importance: Mapped[list[dict[str, Any]]] = mapped_column(
        JSONType, default=list, nullable=False
    )
    preprocessing_info: Mapped[dict[str, Any]] = mapped_column(
        JSONType, default=dict, nullable=False
    )
    artifact_path: Mapped[str] = mapped_column(Text, nullable=False)
    artifact_checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(
        String(30), default="CANDIDATE", nullable=False, index=True
    )
    parent_version_id: Mapped[int | None] = mapped_column(
        ForeignKey("model_versions.id", ondelete="SET NULL"), nullable=True
    )
    trigger_source: Mapped[str] = mapped_column(
        String(50), default="manual", nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )

    ml_model: Mapped["MLModel"] = relationship(back_populates="versions")


class TrainingJob(Base):
    """Tracks asynchronous or synchronous Scikit-learn & AutoML training job execution."""

    __tablename__ = "training_jobs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    dataset_id: Mapped[int] = mapped_column(
        ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False, index=True
    )
    model_id: Mapped[int | None] = mapped_column(
        ForeignKey("ml_models.id", ondelete="SET NULL"), nullable=True
    )
    model_version_id: Mapped[int | None] = mapped_column(
        ForeignKey("model_versions.id", ondelete="SET NULL"), nullable=True
    )
    model_name: Mapped[str] = mapped_column(String(255), nullable=False)
    mode: Mapped[str] = mapped_column(String(32), default="single", nullable=False)
    algorithm: Mapped[str] = mapped_column(String(100), nullable=False)
    current_algorithm: Mapped[str | None] = mapped_column(String(100), nullable=True)
    task_type: Mapped[str] = mapped_column(String(50), nullable=False)
    hyperparameters: Mapped[dict[str, Any]] = mapped_column(JSONType, default=dict)
    test_size: Mapped[float] = mapped_column(Float, default=0.2, nullable=False)
    status: Mapped[str] = mapped_column(String(30), default="QUEUED", nullable=False, index=True)
    stage: Mapped[str] = mapped_column(String(64), default="QUEUED", nullable=False)
    cancel_requested: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    logs: Mapped[list[str]] = mapped_column(JSONType, default=list, nullable=False)
    result_summary: Mapped[dict[str, Any]] = mapped_column(JSONType, default=dict, nullable=False)
    duration_ms: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    started_by: Mapped[int | None] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )
    completed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )


class Deployment(Base):
    """Production deployment record tracking active and historical served models."""

    __tablename__ = "deployments"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    model_id: Mapped[int] = mapped_column(
        ForeignKey("ml_models.id", ondelete="CASCADE"), nullable=False, index=True
    )
    model_version_id: Mapped[int] = mapped_column(
        ForeignKey("model_versions.id", ondelete="CASCADE"), nullable=False, index=True
    )
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False, index=True)
    deployed_by: Mapped[int | None] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    deployed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )
    deactivated_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )


class PredictionRecord(Base):
    """Logged inference payloads, predictions, latency, and optional delayed ground truth."""

    __tablename__ = "prediction_records"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    deployment_id: Mapped[int | None] = mapped_column(
        ForeignKey("deployments.id", ondelete="SET NULL"), nullable=True
    )
    model_version_id: Mapped[int] = mapped_column(
        ForeignKey("model_versions.id", ondelete="CASCADE"), nullable=False, index=True
    )
    input_features: Mapped[dict[str, Any]] = mapped_column(JSONType, nullable=False)
    predicted_value: Mapped[Any] = mapped_column(JSONType, nullable=False)
    prediction_probabilities: Mapped[dict[str, Any] | None] = mapped_column(
        JSONType, nullable=True
    )
    prediction_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    anomaly_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    is_ood: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False, index=True)
    detection_status: Mapped[str] = mapped_column(
        String(50), default="Normal", nullable=False, index=True
    )
    actual_value: Mapped[Any | None] = mapped_column(JSONType, nullable=True)
    is_labeled: Mapped[bool] = mapped_column(
        Boolean, default=False, nullable=False, index=True
    )
    status: Mapped[str] = mapped_column(String(20), default="SUCCESS", nullable=False)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    latency_ms: Mapped[float] = mapped_column(Float, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False, index=True
    )
    labeled_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )


class UnexpectedDataEvent(Base):
    """Stored audit events for schema errors, drift, OOD anomalies, and low prediction confidence."""

    __tablename__ = "unexpected_data_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    model_id: Mapped[int | None] = mapped_column(
        ForeignKey("ml_models.id", ondelete="SET NULL"), nullable=True, index=True
    )
    model_version_id: Mapped[int] = mapped_column(
        ForeignKey("model_versions.id", ondelete="CASCADE"), nullable=False, index=True
    )
    prediction_record_id: Mapped[int | None] = mapped_column(
        ForeignKey("prediction_records.id", ondelete="SET NULL"), nullable=True
    )
    drift_report_id: Mapped[int | None] = mapped_column(
        ForeignKey("drift_reports.id", ondelete="SET NULL"), nullable=True
    )
    event_status: Mapped[str] = mapped_column(String(50), nullable=False, index=True)
    severity: Mapped[str] = mapped_column(String(20), default="WARNING", nullable=False, index=True)
    check_source: Mapped[str] = mapped_column(String(50), nullable=False, index=True)
    affected_features: Mapped[list[str]] = mapped_column(JSONType, default=list, nullable=False)
    explanation: Mapped[str] = mapped_column(Text, nullable=False)
    details: Mapped[dict[str, Any]] = mapped_column(JSONType, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False, index=True
    )


class MonitoringRecord(Base):
    """Periodic monitoring summary combining drift and live predictive performance."""

    __tablename__ = "monitoring_records"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    model_version_id: Mapped[int] = mapped_column(
        ForeignKey("model_versions.id", ondelete="CASCADE"), nullable=False, index=True
    )
    window_size: Mapped[int] = mapped_column(Integer, nullable=False)
    labeled_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    drift_detected: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    drift_share: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    max_psi: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    live_metrics: Mapped[dict[str, Any] | None] = mapped_column(JSONType, nullable=True)
    performance_status: Mapped[str] = mapped_column(
        String(40), default="UNAVAILABLE_NO_LABELS", nullable=False
    )
    performance_degraded: Mapped[bool] = mapped_column(
        Boolean, default=False, nullable=False
    )
    baseline_metric_value: Mapped[float | None] = mapped_column(Float, nullable=True)
    live_metric_value: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False, index=True
    )


class DriftReport(Base):
    """Detailed Evidently and PSI drift inspection report linked to a monitoring record."""

    __tablename__ = "drift_reports"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    model_version_id: Mapped[int] = mapped_column(
        ForeignKey("model_versions.id", ondelete="CASCADE"), nullable=False, index=True
    )
    monitoring_record_id: Mapped[int | None] = mapped_column(
        ForeignKey("monitoring_records.id", ondelete="SET NULL"), nullable=True
    )
    dataset_drift_detected: Mapped[bool] = mapped_column(
        Boolean, default=False, nullable=False
    )
    drifted_columns_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    total_columns_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    drift_share: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    max_psi: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    affected_features: Mapped[list[str]] = mapped_column(JSONType, default=list)
    feature_psi: Mapped[dict[str, Any]] = mapped_column(JSONType, default=dict)
    evidently_summary: Mapped[dict[str, Any]] = mapped_column(JSONType, default=dict)
    dataset_comparison: Mapped[dict[str, Any]] = mapped_column(JSONType, default=dict)
    missing_value_changes: Mapped[dict[str, Any]] = mapped_column(JSONType, default=dict)
    feature_distributions: Mapped[dict[str, Any]] = mapped_column(JSONType, default=dict)
    prediction_drift: Mapped[dict[str, Any]] = mapped_column(JSONType, default=dict)
    performance_summary: Mapped[dict[str, Any]] = mapped_column(JSONType, default=dict)
    report_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False, index=True
    )


class RetrainingJob(Base):
    """Audit log of automatic or manual retraining and champion-challenger gating."""

    __tablename__ = "retraining_jobs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    model_id: Mapped[int] = mapped_column(
        ForeignKey("ml_models.id", ondelete="CASCADE"), nullable=False, index=True
    )
    trigger_reason: Mapped[str] = mapped_column(String(255), nullable=False)
    champion_version_id: Mapped[int] = mapped_column(
        ForeignKey("model_versions.id", ondelete="CASCADE"), nullable=False
    )
    challenger_version_id: Mapped[int | None] = mapped_column(
        ForeignKey("model_versions.id", ondelete="SET NULL"), nullable=True
    )
    status: Mapped[str] = mapped_column(String(30), default="STARTED", nullable=False)
    promoted: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    comparison_summary: Mapped[dict[str, Any]] = mapped_column(JSONType, default=dict)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )
    completed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )


class Alert(Base):
    """Operational alerts raised by monitoring, Cloud Watchdog, and deployment gates."""

    __tablename__ = "alerts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    severity: Mapped[str] = mapped_column(String(20), nullable=False, index=True)
    category: Mapped[str] = mapped_column(String(50), nullable=False, index=True)
    alert_type: Mapped[str] = mapped_column(String(80), default="SYSTEM", nullable=False, index=True)
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    message: Mapped[str] = mapped_column(Text, nullable=False)
    details: Mapped[dict[str, Any] | None] = mapped_column(JSONType, nullable=True)
    model_id: Mapped[int | None] = mapped_column(
        ForeignKey("ml_models.id", ondelete="SET NULL"), nullable=True, index=True
    )
    model_version_id: Mapped[int | None] = mapped_column(
        ForeignKey("model_versions.id", ondelete="SET NULL"), nullable=True
    )
    resolution_status: Mapped[str] = mapped_column(
        String(30), default="OPEN", nullable=False, index=True
    )
    resolution_notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    acknowledged: Mapped[bool] = mapped_column(
        Boolean, default=False, nullable=False, index=True
    )
    acknowledged_by: Mapped[int | None] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False, index=True
    )
    acknowledged_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    resolved_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )


class WatchdogExecutionHistory(Base):
    """Audit log of every Cloud Watchdog scheduled or manual inspection tick."""

    __tablename__ = "watchdog_execution_history"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    model_version_id: Mapped[int | None] = mapped_column(
        ForeignKey("model_versions.id", ondelete="SET NULL"), nullable=True, index=True
    )
    model_name: Mapped[str | None] = mapped_column(String(255), nullable=True)
    health_status: Mapped[str] = mapped_column(String(40), default="Healthy", nullable=False)
    execution_duration_ms: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    samples_checked: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    drift_detected: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    max_psi: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    drift_results: Mapped[dict[str, Any]] = mapped_column(JSONType, default=dict)
    performance_degraded: Mapped[bool] = mapped_column(
        Boolean, default=False, nullable=False
    )
    performance_results: Mapped[dict[str, Any]] = mapped_column(JSONType, default=dict)
    data_quality_summary: Mapped[dict[str, Any]] = mapped_column(JSONType, default=dict)
    prediction_errors_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    detected_issues: Mapped[list[str]] = mapped_column(JSONType, default=list)
    action_taken: Mapped[str] = mapped_column(String(255), nullable=False)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    details: Mapped[dict[str, Any]] = mapped_column(JSONType, default=dict)
    executed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False, index=True
    )


class WatchdogSettings(Base):
    """Persisted Cloud Watchdog runtime configuration and last execution state."""

    __tablename__ = "watchdog_settings"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, default=1)
    enabled: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    interval_seconds: Mapped[int] = mapped_column(Integer, default=60, nullable=False)
    min_incoming_records: Mapped[int] = mapped_column(Integer, default=10, nullable=False)
    allow_auto_retrain: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    retraining_approval_mode: Mapped[str] = mapped_column(
        String(30), default="auto", nullable=False
    )
    min_drifted_features_for_retrain: Mapped[int] = mapped_column(
        Integer, default=2, nullable=False
    )
    auto_rollback_on_failure: Mapped[bool] = mapped_column(
        Boolean, default=True, nullable=False
    )
    psi_warning_threshold: Mapped[float] = mapped_column(
        Float, default=0.10, nullable=False
    )
    psi_critical_threshold: Mapped[float] = mapped_column(
        Float, default=0.25, nullable=False
    )
    drift_share_threshold: Mapped[float] = mapped_column(
        Float, default=0.30, nullable=False
    )
    performance_drop_threshold: Mapped[float] = mapped_column(
        Float, default=0.05, nullable=False
    )
    missing_rate_warning_threshold: Mapped[float] = mapped_column(
        Float, default=0.05, nullable=False
    )
    cooldown_minutes: Mapped[int] = mapped_column(Integer, default=15, nullable=False)
    min_improvement_delta: Mapped[float] = mapped_column(
        Float, default=0.0, nullable=False
    )
    min_labeled_samples_for_retraining: Mapped[int] = mapped_column(
        Integer, default=5, nullable=False
    )
    repeated_drift_windows_required: Mapped[int] = mapped_column(
        Integer, default=1, nullable=False
    )
    low_confidence_threshold: Mapped[float] = mapped_column(
        Float, default=0.60, nullable=False
    )
    ood_rate_warning_threshold: Mapped[float] = mapped_column(
        Float, default=0.15, nullable=False
    )
    last_checked_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    last_retrained_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
