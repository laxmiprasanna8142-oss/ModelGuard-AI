from collections.abc import Generator
import logging
import re

from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import settings
from app.db.base import Base

logger = logging.getLogger(__name__)
_CREDENTIAL_URI_RE = re.compile(r"://([^:@/\s]+):([^@/\s]+)@")


engine = create_engine(
    settings.database_url,
    pool_pre_ping=True,
    future=True,
)

SessionLocal = sessionmaker(
    bind=engine,
    autocommit=False,
    autoflush=False,
    expire_on_commit=False,
)


def get_db() -> Generator[Session, None, None]:
    """Yield a SQLAlchemy session per request and ensure cleanup."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def _ensure_additive_columns() -> None:
    """Safely add new non-breaking columns to pre-existing SQLite/PostgreSQL databases."""
    inspector = inspect(engine)
    dialect = engine.dialect.name
    json_sql = "JSONB" if dialect == "postgresql" else "JSON"
    bool_false = "FALSE" if dialect == "postgresql" else "0"

    migrations: dict[str, dict[str, str]] = {
        "ml_models": {
            "origin": "VARCHAR(20) NOT NULL DEFAULT 'TRAINED'",
        },
        "model_versions": {
            "origin": "VARCHAR(20) NOT NULL DEFAULT 'TRAINED'",
            "framework": "VARCHAR(64) NOT NULL DEFAULT 'scikit-learn'",
            "framework_version": "VARCHAR(64)",
            "dependency_versions": f"{json_sql} NOT NULL DEFAULT '{{}}'",
            "import_metadata": f"{json_sql} NOT NULL DEFAULT '{{}}'",
        },
        "training_jobs": {
            "mode": "VARCHAR(32) NOT NULL DEFAULT 'single'",
            "current_algorithm": "VARCHAR(100)",
            "cancel_requested": f"BOOLEAN NOT NULL DEFAULT {bool_false}",
            "stage": "VARCHAR(64) NOT NULL DEFAULT 'QUEUED'",
            "logs": f"{json_sql} NOT NULL DEFAULT '[]'",
            "result_summary": f"{json_sql} NOT NULL DEFAULT '{{}}'",
            "duration_ms": "FLOAT NOT NULL DEFAULT 0.0",
        },
        "prediction_records": {
            "prediction_confidence": "FLOAT",
            "anomaly_score": "FLOAT",
            "is_ood": f"BOOLEAN NOT NULL DEFAULT {bool_false}",
            "detection_status": "VARCHAR(50) NOT NULL DEFAULT 'Normal'",
        },
        "watchdog_settings": {
            "min_labeled_samples_for_retraining": "INTEGER NOT NULL DEFAULT 5",
            "repeated_drift_windows_required": "INTEGER NOT NULL DEFAULT 1",
            "low_confidence_threshold": "FLOAT NOT NULL DEFAULT 0.60",
            "ood_rate_warning_threshold": "FLOAT NOT NULL DEFAULT 0.15",
        },
    }

    existing_tables = set(inspector.get_table_names())
    with engine.begin() as conn:
        for table_name, cols in migrations.items():
            if table_name not in existing_tables:
                continue
            existing_cols = {c["name"] for c in inspector.get_columns(table_name)}
            for col_name, col_def in cols.items():
                if col_name not in existing_cols:
                    conn.execute(
                        text(f"ALTER TABLE {table_name} ADD COLUMN {col_name} {col_def}")
                    )

        if dialect == "sqlite":
            from alembic.migration import MigrationContext
            from alembic.operations import Operations

            op = Operations(MigrationContext.configure(conn))
            for table_name, col_checks in (
                ("ml_models", ["dataset_id"]),
                ("model_versions", ["dataset_id", "primary_metric_value"]),
            ):
                if table_name not in existing_tables:
                    continue
                pragma_rows = conn.execute(text(f"PRAGMA table_info({table_name})")).fetchall()
                notnull_map = {r[1]: bool(r[3]) for r in pragma_rows}
                cols_to_relax = [c for c in col_checks if notnull_map.get(c, False)]
                if cols_to_relax:
                    conn.execute(text("PRAGMA foreign_keys=OFF"))
                    with op.batch_alter_table(table_name) as batch_op:
                        for col_name in cols_to_relax:
                            batch_op.alter_column(col_name, nullable=True)
                    conn.execute(text("PRAGMA foreign_keys=ON"))


def init_db() -> None:
    """Create database tables if they do not exist and sync additive columns."""
    import app.db.models  # noqa: F401

    Base.metadata.create_all(bind=engine)
    _ensure_additive_columns()


def _sanitize_db_error(raw: str) -> str:
    """Redact any embedded URI credentials and keep public DB health messages concise."""
    masked = _CREDENTIAL_URI_RE.sub(r"://\1:***@", raw)
    first_line = masked.splitlines()[0] if masked else "Database connection failed."
    return first_line[:240]


def check_db_connection() -> tuple[bool, str]:
    """Verify database connectivity and return status plus sanitized diagnostic message."""
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True, "connected"
    except Exception as exc:
        logger.debug("Database connectivity check failed: %s", _CREDENTIAL_URI_RE.sub(r"://\1:***@", str(exc)))
        return False, _sanitize_db_error(str(exc))
