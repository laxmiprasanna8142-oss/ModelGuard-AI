import os
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


BACKEND_DIR = Path(__file__).resolve().parents[2]
PROJECT_ROOT = BACKEND_DIR.parent


class Settings(BaseSettings):
    """Application settings loaded from environment variables or .env file."""

    app_name: str = "ModelGuard AI"
    app_version: str = "0.2.0"
    app_env: str = "development"
    api_v1_prefix: str = "/api/v1"

    # Database (never hardcode production credentials; override via DATABASE_URL)
    database_url: str = os.getenv(
        "DATABASE_URL",
        "postgresql+psycopg://postgres:postgres@localhost:5432/modelguard_ai",
    )

    # Authentication & JWT (override SECRET_KEY via environment variable)
    secret_key: str = os.getenv("SECRET_KEY", "dev-only-change-me-in-production")
    access_token_expire_minutes: int = 120
    auth_required: bool = True

    storage_dir: Path = BACKEND_DIR / "storage"
    max_upload_size_mb: int = 50

    # Cloud Watchdog & Monitoring Defaults
    watchdog_enabled: bool = True
    watchdog_interval_seconds: int = 60
    drift_psi_warning_threshold: float = 0.10
    drift_psi_critical_threshold: float = 0.25
    drift_share_trigger_threshold: float = 0.30
    performance_drop_threshold: float = 0.05
    min_samples_for_drift: int = 30
    min_labeled_samples_for_perf: int = 20
    retraining_cooldown_minutes: int = 15
    min_improvement_delta: float = 0.0

    cors_origins: list[str] = ["http://localhost:5173", "http://127.0.0.1:5173"]

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
