"""automl_studio_job_controls

Revision ID: c4e9b2d17a33
Revises: 8f2b1c4d9a10
Create Date: 2026-12-12 11:50:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy import Text
from sqlalchemy.dialects import postgresql

revision: str = "c4e9b2d17a33"
down_revision: Union[str, Sequence[str], None] = "8f2b1c4d9a10"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def _json_type():
    return sa.JSON().with_variant(postgresql.JSONB(astext_type=Text()), "postgresql")


def upgrade() -> None:
    """Add AutoML mode, current_algorithm, cancel_requested, and result_summary to training_jobs."""
    with op.batch_alter_table("training_jobs") as batch_op:
        batch_op.add_column(
            sa.Column("mode", sa.String(length=32), nullable=False, server_default="single")
        )
        batch_op.add_column(
            sa.Column("current_algorithm", sa.String(length=100), nullable=True)
        )
        batch_op.add_column(
            sa.Column("cancel_requested", sa.Boolean(), nullable=False, server_default=sa.false())
        )
        batch_op.add_column(
            sa.Column("result_summary", _json_type(), nullable=False, server_default="{}")
        )


def downgrade() -> None:
    """Revert AutoML training_jobs columns."""
    with op.batch_alter_table("training_jobs") as batch_op:
        batch_op.drop_column("result_summary")
        batch_op.drop_column("cancel_requested")
        batch_op.drop_column("current_algorithm")
        batch_op.drop_column("mode")
