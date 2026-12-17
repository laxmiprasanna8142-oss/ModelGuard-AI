from datetime import datetime
from typing import Any
from pydantic import BaseModel, ConfigDict, Field


class UserRegisterRequest(BaseModel):
    email: str = Field(..., min_length=5, max_length=255)
    full_name: str = Field(..., min_length=2, max_length=255)
    password: str = Field(..., min_length=6, max_length=128)
    role: str = Field(
        default="ml_engineer",
        pattern="^(viewer|ml_engineer|operator|admin)$",
    )


class UserLoginRequest(BaseModel):
    email: str
    password: str


class UserResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    email: str
    full_name: str
    role: str
    is_active: bool
    created_at: datetime


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserResponse


class DatasetColumnResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    column_name: str
    dtype: str
    role: str
    missing_count: int
    unique_count: int
    stats: dict[str, Any]


class DatasetResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    filename: str
    target_column: str | None
    task_type: str | None
    row_count: int
    feature_count: int
    missing_rate: float
    duplicate_count: int = 0
    invalid_value_count: int = 0
    preprocessing_status: str = "RAW"
    created_at: datetime


class DatasetDetailResponse(DatasetResponse):
    columns: list[DatasetColumnResponse] = []
    preview_rows: list[dict[str, Any]] = []
    quality_report: dict[str, Any] = {}
    preprocessing_config: dict[str, Any] | None = None
    preprocessing_summary: dict[str, Any] | None = None


class TargetSelectionRequest(BaseModel):
    target_column: str = Field(..., min_length=1, max_length=255)
    task_type: str | None = Field(default=None, pattern="^(classification|regression)$")


class PreprocessDatasetRequest(BaseModel):
    target_column: str | None = None
    task_type: str | None = Field(default=None, pattern="^(classification|regression)$")
    selected_features: list[str] | None = None
    remove_duplicates: bool = True
    missing_numeric_strategy: str = Field(
        default="median", pattern="^(median|mean|constant_zero|drop_rows)$"
    )
    missing_categorical_strategy: str = Field(
        default="most_frequent", pattern="^(most_frequent|constant_missing|drop_rows)$"
    )
    scaling_strategy: str = Field(
        default="standard", pattern="^(standard|minmax|robust|none)$"
    )
    encoding_strategy: str = Field(default="onehot", pattern="^(onehot|ordinal)$")
    outlier_strategy: str = Field(default="none", pattern="^(none|clip_iqr)$")
    split_strategy: str = Field(
        default="auto", pattern="^(auto|stratified|random|time_based)$"
    )
    time_column: str | None = None
    train_ratio: float = Field(default=0.70, ge=0.4, le=0.9)
    val_ratio: float = Field(default=0.15, ge=0.05, le=0.4)
    test_ratio: float = Field(default=0.15, ge=0.05, le=0.4)
    stratify: bool = True
    random_state: int = 42


class TrainingStartRequest(BaseModel):
    dataset_id: int
    model_name: str = Field(..., min_length=2, max_length=255)
    task_type: str | None = Field(default=None, pattern="^(classification|regression)$")
    algorithm: str
    test_size: float = Field(default=0.2, ge=0.1, le=0.45)
    hyperparameters: dict[str, Any] = Field(default_factory=dict)
    run_sync: bool = False


class MultiModelCompareRequest(BaseModel):
    dataset_id: int
    model_name: str = Field(..., min_length=2, max_length=255)
    task_type: str | None = Field(default=None, pattern="^(classification|regression)$")
    algorithms: list[str] | None = None
    test_size: float = Field(default=0.2, ge=0.1, le=0.45)
    hyperparameters_by_algorithm: dict[str, dict[str, Any]] = Field(default_factory=dict)


class AutoMLStartRequest(BaseModel):
    dataset_id: int
    model_name: str = Field(default="ModelGuardAutoML", min_length=2, max_length=255)
    target_column: str | None = None
    task_type: str | None = Field(default=None, pattern="^(classification|regression)$")
    mode: str = Field(default="quick_automl", pattern="^(quick_automl|advanced)$")
    algorithms: list[str] | None = None
    test_size: float = Field(default=0.2, ge=0.1, le=0.45)
    hyperparameters_by_algorithm: dict[str, dict[str, Any]] = Field(default_factory=dict)
    preprocessing_config: PreprocessDatasetRequest | None = None
    time_budget_seconds: int = Field(default=120, ge=5, le=1800)
    cv_folds: int = Field(default=3, ge=0, le=10)
    tuning_mode: str = Field(default="default", pattern="^(default|randomized)$")
    sample_size: int | None = Field(default=None, ge=30, le=200000)
    run_sync: bool = False


class TrainingJobResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    dataset_id: int
    model_id: int | None
    model_version_id: int | None
    model_name: str
    mode: str = "single"
    algorithm: str
    current_algorithm: str | None = None
    task_type: str
    hyperparameters: dict[str, Any]
    test_size: float
    status: str
    stage: str = "QUEUED"
    cancel_requested: bool = False
    logs: list[str] = []
    result_summary: dict[str, Any] = {}
    duration_ms: float = 0.0
    error_message: str | None
    created_at: datetime
    completed_at: datetime | None


class ModelVersionResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    model_id: int
    dataset_id: int | None = None
    origin: str = "TRAINED"
    version_number: int
    version_tag: str
    algorithm: str
    task_type: str
    framework: str = "scikit-learn"
    framework_version: str | None = None
    dependency_versions: dict[str, Any] = {}
    import_metadata: dict[str, Any] = {}
    hyperparameters: dict[str, Any]
    metrics: dict[str, Any]
    primary_metric_name: str
    primary_metric_value: float | None = None
    training_duration_ms: float = 0.0
    feature_columns: list[str] = []
    target_column: str | None = None
    feature_importance: list[dict[str, Any]] = []
    preprocessing_info: dict[str, Any] = {}
    artifact_path: str | None = None
    artifact_checksum: str
    status: str
    parent_version_id: int | None
    trigger_source: str
    created_at: datetime


class MLModelResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    dataset_id: int | None = None
    origin: str = "TRAINED"
    task_type: str
    description: str | None
    created_at: datetime
    versions: list[ModelVersionResponse] = []


class DeployRequest(BaseModel):
    model_version_id: int
    notes: str | None = None


class DeploymentResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    model_id: int
    model_version_id: int
    is_active: bool
    notes: str | None
    deployed_at: datetime
    deactivated_at: datetime | None


class PredictionRequest(BaseModel):
    model_version_id: int | None = None
    features: dict[str, Any]


class BatchPredictionRequest(BaseModel):
    model_version_id: int | None = None
    records: list[dict[str, Any]] = Field(..., min_length=1, max_length=1000)


class GroundTruthFeedbackRequest(BaseModel):
    actual_value: Any


class PredictionRecordResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    deployment_id: int | None
    model_version_id: int
    input_features: dict[str, Any]
    predicted_value: Any
    prediction_probabilities: dict[str, Any] | None
    prediction_confidence: float | None = None
    anomaly_score: float | None = None
    is_ood: bool = False
    detection_status: str = "Normal"
    actual_value: Any | None
    is_labeled: bool
    latency_ms: float
    created_at: datetime
    labeled_at: datetime | None


class UnexpectedDataEventResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    model_id: int | None = None
    model_version_id: int
    prediction_record_id: int | None = None
    drift_report_id: int | None = None
    event_status: str
    severity: str
    check_source: str
    affected_features: list[str] = []
    explanation: str
    details: dict[str, Any] = {}
    created_at: datetime


class IncomingSimulateRequest(BaseModel):
    model_version_id: int | None = None
    n_samples: int = Field(default=50, ge=10, le=500)
    drift_intensity: str = Field(default="none", pattern="^(none|moderate|severe)$")
    include_labels: bool = False


class DriftRunRequest(BaseModel):
    model_version_id: int | None = None
    window_size: int = Field(default=200, ge=5, le=5000)


class DriftReportResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    model_version_id: int
    monitoring_record_id: int | None
    dataset_drift_detected: bool
    drifted_columns_count: int
    total_columns_count: int
    drift_share: float
    max_psi: float
    affected_features: list[str] = []
    feature_psi: dict[str, Any]
    evidently_summary: dict[str, Any]
    dataset_comparison: dict[str, Any] = {}
    missing_value_changes: dict[str, Any] = {}
    feature_distributions: dict[str, Any] = {}
    prediction_drift: dict[str, Any] = {}
    performance_summary: dict[str, Any] = {}
    report_path: str | None
    created_at: datetime


class MonitoringRecordResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    model_version_id: int
    window_size: int
    labeled_count: int
    drift_detected: bool
    drift_share: float
    max_psi: float
    live_metrics: dict[str, Any] | None
    performance_status: str = "UNAVAILABLE_NO_LABELS"
    performance_degraded: bool
    baseline_metric_value: float | None
    live_metric_value: float | None
    created_at: datetime


class RetrainingTriggerRequest(BaseModel):
    model_id: int | None = None
    trigger_reason: str = "Manual retraining trigger"
    algorithm: str | None = None
    use_demo_dataset: bool = False
    require_manual_approval: bool | None = None


class RetrainingJobResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    model_id: int
    trigger_reason: str
    champion_version_id: int
    challenger_version_id: int | None
    status: str
    promoted: bool
    comparison_summary: dict[str, Any]
    error_message: str | None
    started_at: datetime
    completed_at: datetime | None


class AlertResolveRequest(BaseModel):
    resolution_notes: str | None = None


class AlertResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    severity: str
    category: str
    alert_type: str = "SYSTEM"
    title: str
    message: str
    details: dict[str, Any] | None
    model_id: int | None = None
    model_version_id: int | None
    resolution_status: str = "OPEN"
    resolution_notes: str | None = None
    acknowledged: bool
    created_at: datetime
    acknowledged_at: datetime | None
    resolved_at: datetime | None = None


class WatchdogConfigUpdate(BaseModel):
    enabled: bool
    interval_seconds: int = Field(..., ge=1, le=3600)
    min_incoming_records: int = Field(default=10, ge=5, le=1000)
    allow_auto_retrain: bool = True
    retraining_approval_mode: str = Field(
        default="auto", pattern="^(auto|manual_approval)$"
    )
    min_drifted_features_for_retrain: int = Field(default=2, ge=1, le=50)
    auto_rollback_on_failure: bool = True
    psi_warning_threshold: float = Field(..., ge=0.01, le=2.0)
    psi_critical_threshold: float = Field(..., ge=0.05, le=5.0)
    drift_share_threshold: float = Field(..., ge=0.05, le=1.0)
    performance_drop_threshold: float = Field(..., ge=0.01, le=0.9)
    missing_rate_warning_threshold: float = Field(default=0.05, ge=0.01, le=1.0)
    cooldown_minutes: int = Field(..., ge=0, le=1440)
    min_improvement_delta: float = Field(..., ge=-0.1, le=0.5)
    min_labeled_samples_for_retraining: int = Field(default=5, ge=5, le=5000)
    repeated_drift_windows_required: int = Field(default=1, ge=1, le=20)
    low_confidence_threshold: float = Field(default=0.60, ge=0.1, le=0.99)
    ood_rate_warning_threshold: float = Field(default=0.15, ge=0.01, le=1.0)


class WatchdogExecutionResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    model_version_id: int | None
    model_name: str | None = None
    health_status: str = "Healthy"
    execution_duration_ms: float = 0.0
    samples_checked: int
    drift_detected: bool
    max_psi: float
    drift_results: dict[str, Any] = {}
    performance_degraded: bool
    performance_results: dict[str, Any] = {}
    data_quality_summary: dict[str, Any] = {}
    prediction_errors_count: int = 0
    detected_issues: list[str] = []
    action_taken: str
    error_message: str | None = None
    details: dict[str, Any]
    executed_at: datetime
