"""lifecycle_import_and_ood_upgrade

Revision ID: 8f2b1c4d9a10
Revises: 74a7c9155e83
Create Date: 2026-12-12 10:55:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy import Text
from sqlalchemy.dialects import postgresql

revision: str = "8f2b1c4d9a10"
down_revision: Union[str, Sequence[str], None] = "74a7c9155e83"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def _json_type():
    return sa.JSON().with_variant(postgresql.JSONB(astext_type=Text()), "postgresql")


def upgrade() -> None:
    """Add model import metadata, training stages/logs, OOD/confidence fields, and unexpected_data_events."""
    with op.batch_alter_table("ml_models") as batch_op:
        batch_op.alter_column("dataset_id", existing_type=sa.Integer(), nullable=True)
        batch_op.add_column(
            sa.Column("origin", sa.String(length=20), nullable=False, server_default="TRAINED")
        )
        batch_op.create_index("ix_ml_models_origin", ["origin"], unique=False)

    with op.batch_alter_table("model_versions") as batch_op:
        batch_op.alter_column("dataset_id", existing_type=sa.Integer(), nullable=True)
        batch_op.alter_column("primary_metric_value", existing_type=sa.Float(), nullable=True)
        batch_op.add_column(
            sa.Column("origin", sa.String(length=20), nullable=False, server_default="TRAINED")
        )
        batch_op.add_column(
            sa.Column("framework", sa.String(length=64), nullable=False, server_default="scikit-learn")
        )
        batch_op.add_column(sa.Column("framework_version", sa.String(length=64), nullable=True))
        batch_op.add_column(
            sa.Column("dependency_versions", _json_type(), nullable=False, server_default="{}")
        )
        batch_op.add_column(
            sa.Column("import_metadata", _json_type(), nullable=False, server_default="{}")
        )
        batch_op.create_index("ix_model_versions_origin", ["origin"], unique=False)

    with op.batch_alter_table("training_jobs") as batch_op:
        batch_op.add_column(
            sa.Column("stage", sa.String(length=64), nullable=False, server_default="QUEUED")
        )
        batch_op.add_column(
            sa.Column("logs", _json_type(), nullable=False, server_default="[]")
        )
        batch_op.add_column(
            sa.Column("duration_ms", sa.Float(), nullable=False, server_default="0.0")
        )

    with op.batch_alter_table("prediction_records") as batch_op:
        batch_op.add_column(sa.Column("prediction_confidence", sa.Float(), nullable=True))
        batch_op.add_column(sa.Column("anomaly_score", sa.Float(), nullable=True))
        batch_op.add_column(
            sa.Column("is_ood", sa.Boolean(), nullable=False, server_default=sa.false())
        )
        batch_op.add_column(
            sa.Column("detection_status", sa.String(length=50), nullable=False, server_default="Normal")
        )
        batch_op.create_index("ix_prediction_records_is_ood", ["is_ood"], unique=False)
        batch_op.create_index(
            "ix_prediction_records_detection_status", ["detection_status"], unique=False
        )

    with op.batch_alter_table("watchdog_settings") as batch_op:
        batch_op.add_column(
            sa.Column(
                "min_labeled_samples_for_retraining",
                sa.Integer(),
                nullable=False,
                server_default="5",
            )
        )
        batch_op.add_column(
            sa.Column(
                "repeated_drift_windows_required",
                sa.Integer(),
                nullable=False,
                server_default="1",
            )
        )
        batch_op.add_column(
            sa.Column(
                "low_confidence_threshold",
                sa.Float(),
                nullable=False,
                server_default="0.6",
            )
        )
        batch_op.add_column(
            sa.Column(
                "ood_rate_warning_threshold",
                sa.Float(),
                nullable=False,
                server_default="0.15",
            )
        )

    op.create_table(
        "unexpected_data_events",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("model_id", sa.Integer(), nullable=True),
        sa.Column("model_version_id", sa.Integer(), nullable=False),
        sa.Column("prediction_record_id", sa.Integer(), nullable=True),
        sa.Column("drift_report_id", sa.Integer(), nullable=True),
        sa.Column("event_status", sa.String(length=50), nullable=False),
        sa.Column("severity", sa.String(length=20), nullable=False),
        sa.Column("check_source", sa.String(length=50), nullable=False),
        sa.Column("affected_features", _json_type(), nullable=False),
        sa.Column("explanation", sa.Text(), nullable=False),
        sa.Column("details", _json_type(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["drift_report_id"], ["drift_reports.id"], ondelete="SET NULL"),
        sa.ForeignKeyConstraint(["model_id"], ["ml_models.id"], ondelete="SET NULL"),
        sa.ForeignKeyConstraint(
            ["model_version_id"], ["model_versions.id"], ondelete="CASCADE"
        ),
        sa.ForeignKeyConstraint(
            ["prediction_record_id"], ["prediction_records.id"], ondelete="SET NULL"
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_unexpected_data_events_id", "unexpected_data_events", ["id"], unique=False)
    op.create_index(
        "ix_unexpected_data_events_model_id", "unexpected_data_events", ["model_id"], unique=False
    )
    op.create_index(
        "ix_unexpected_data_events_model_version_id",
        "unexpected_data_events",
        ["model_version_id"],
        unique=False,
    )
    op.create_index(
        "ix_unexpected_data_events_event_status",
        "unexpected_data_events",
        ["event_status"],
        unique=False,
    )
    op.create_index(
        "ix_unexpected_data_events_severity",
        "unexpected_data_events",
        ["severity"],
        unique=False,
    )
    op.create_index(
        "ix_unexpected_data_events_check_source",
        "unexpected_data_events",
        ["check_source"],
        unique=False,
    )
    op.create_index(
        "ix_unexpected_data_events_created_at",
        "unexpected_data_events",
        ["created_at"],
        unique=False,
    )


def downgrade() -> None:
    """Revert lifecycle import & OOD upgrade."""
    op.drop_table("unexpected_data_events")
    with op.batch_alter_table("watchdog_settings") as batch_op:
        batch_op.drop_column("ood_rate_warning_threshold")
        batch_op.drop_column("low_confidence_threshold")
        batch_op.drop_column("repeated_drift_windows_required")
        batch_op.drop_column("min_labeled_samples_for_retraining")
    with op.batch_alter_table("prediction_records") as batch_op:
        batch_op.drop_column("detection_status")
        batch_op.drop_column("is_ood")
        batch_op.drop_column("anomaly_score")
        batch_op.drop_column("prediction_confidence")
    with op.batch_alter_table("training_jobs") as batch_op:
        batch_op.drop_column("duration_ms")
        batch_op.drop_column("logs")
        batch_op.drop_column("stage")
    with op.batch_alter_table("model_versions") as batch_op:
        batch_op.drop_column("import_metadata")
        batch_op.drop_column("dependency_versions")
        batch_op.drop_column("framework_version")
        batch_op.drop_column("framework")
        batch_op.drop_column("origin")
    with op.batch_alter_table("ml_models") as batch_op:
        batch_op.drop_column("origin")
