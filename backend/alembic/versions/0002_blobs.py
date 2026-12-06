"""blob store for STORAGE_BACKEND=postgres

Revision ID: 0002
Revises: 0001

Small single-service deployments (for example the Render demo) have no S3-compatible object store,
so uploaded files can live in Postgres instead. Unused when STORAGE_BACKEND=s3.
"""
import sqlalchemy as sa
from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "blobs",
        sa.Column("key", sa.Text, primary_key=True),
        sa.Column("content_type", sa.Text, nullable=False),
        sa.Column("data", sa.LargeBinary, nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )


def downgrade() -> None:
    op.drop_table("blobs")
