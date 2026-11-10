"""initial schema

Revision ID: 0001
Revises:
"""
import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import Vector
from sqlalchemy.dialects import postgresql as pg

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None

EMBED_DIM = 1024
role = pg.ENUM("patient", "clinician", "radiologist", "researcher", "admin", name="role", create_type=False)
job_status = pg.ENUM("queued", "processing", "completed", "failed", name="job_status", create_type=False)


def _ts():
    return sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False)


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    role.create(op.get_bind(), checkfirst=True)
    job_status.create(op.get_bind(), checkfirst=True)

    op.create_table(
        "users",
        sa.Column("id", pg.UUID(as_uuid=True), primary_key=True),
        sa.Column("email", sa.String(320), nullable=False),
        sa.Column("password_hash", sa.String(255), nullable=False),
        sa.Column("full_name", sa.String(200), nullable=False),
        sa.Column("role", role, nullable=False),
        sa.Column("is_active", sa.Boolean, nullable=False, server_default=sa.true()),
        _ts(),
    )
    op.create_index("ix_users_email", "users", ["email"], unique=True)

    op.create_table(
        "patients",
        sa.Column("id", pg.UUID(as_uuid=True), primary_key=True),
        sa.Column("mrn", sa.String(64), nullable=False, unique=True),
        sa.Column("full_name", sa.String(200), nullable=False),
        sa.Column("dob", sa.Date),
        sa.Column("sex", sa.String(16)),
        sa.Column("owner_user_id", pg.UUID(as_uuid=True), sa.ForeignKey("users.id", ondelete="SET NULL")),
        _ts(),
    )

    op.create_table(
        "care_team",
        sa.Column("patient_id", pg.UUID(as_uuid=True), sa.ForeignKey("patients.id", ondelete="CASCADE"),
                  primary_key=True),
        sa.Column("user_id", pg.UUID(as_uuid=True), sa.ForeignKey("users.id", ondelete="CASCADE"),
                  primary_key=True),
    )
    op.create_index("ix_care_team_user", "care_team", ["user_id"])

    op.create_table(
        "documents",
        sa.Column("id", pg.UUID(as_uuid=True), primary_key=True),
        sa.Column("patient_id", pg.UUID(as_uuid=True), sa.ForeignKey("patients.id", ondelete="CASCADE")),
        sa.Column("uploaded_by", pg.UUID(as_uuid=True), sa.ForeignKey("users.id"), nullable=False),
        sa.Column("filename", sa.String(255), nullable=False),
        sa.Column("content_type", sa.String(100), nullable=False),
        sa.Column("storage_key", sa.String(512), nullable=False),
        sa.Column("sha256", sa.String(64), nullable=False),
        sa.Column("status", job_status, nullable=False),
        sa.Column("page_count", sa.Integer),
        sa.Column("ocr_pages", sa.Integer),
        sa.Column("doc_type", sa.String(100)),
        sa.Column("summary", sa.Text),
        sa.Column("entities", pg.JSONB),
        sa.Column("error", sa.Text),
        sa.Column("processing_ms", sa.Integer),
        _ts(),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.UniqueConstraint("patient_id", "sha256", name="uq_document_patient_sha"),
    )
    op.create_index("ix_documents_patient_id", "documents", ["patient_id"])

    op.create_table(
        "chunks",
        sa.Column("id", pg.UUID(as_uuid=True), primary_key=True),
        sa.Column("document_id", pg.UUID(as_uuid=True), sa.ForeignKey("documents.id", ondelete="CASCADE"),
                  nullable=False),
        sa.Column("patient_id", pg.UUID(as_uuid=True)),
        sa.Column("ord", sa.Integer, nullable=False),
        sa.Column("page", sa.Integer),
        sa.Column("section", sa.String(100)),
        sa.Column("content", sa.Text, nullable=False),
        sa.Column("tsv", pg.TSVECTOR,
                  sa.Computed("to_tsvector('english', coalesce(section,'') || ' ' || content)", persisted=True)),
        sa.Column("embedding", Vector(EMBED_DIM)),
    )
    op.create_index("ix_chunks_document_id", "chunks", ["document_id"])
    op.create_index("ix_chunks_patient_id", "chunks", ["patient_id"])
    op.create_index("ix_chunks_tsv", "chunks", ["tsv"], postgresql_using="gin")
    op.execute(
        "CREATE INDEX ix_chunks_embedding_hnsw ON chunks USING hnsw (embedding vector_cosine_ops) "
        "WITH (m = 16, ef_construction = 64)"
    )

    op.create_table(
        "medical_images",
        sa.Column("id", pg.UUID(as_uuid=True), primary_key=True),
        sa.Column("patient_id", pg.UUID(as_uuid=True), sa.ForeignKey("patients.id", ondelete="CASCADE"),
                  nullable=False),
        sa.Column("uploaded_by", pg.UUID(as_uuid=True), sa.ForeignKey("users.id"), nullable=False),
        sa.Column("filename", sa.String(255), nullable=False),
        sa.Column("content_type", sa.String(100), nullable=False),
        sa.Column("storage_key", sa.String(512), nullable=False),
        sa.Column("modality", sa.String(16), nullable=False),
        sa.Column("status", job_status, nullable=False),
        sa.Column("error", sa.Text),
        _ts(),
    )
    op.create_index("ix_medical_images_patient_id", "medical_images", ["patient_id"])

    op.create_table(
        "predictions",
        sa.Column("id", pg.UUID(as_uuid=True), primary_key=True),
        sa.Column("image_id", pg.UUID(as_uuid=True), sa.ForeignKey("medical_images.id", ondelete="CASCADE"),
                  nullable=False),
        sa.Column("model_name", sa.String(100), nullable=False),
        sa.Column("model_version", sa.String(50), nullable=False),
        sa.Column("findings", pg.JSONB, nullable=False),
        sa.Column("heatmap_key", sa.String(512)),
        sa.Column("latency_ms", sa.Float, nullable=False),
        _ts(),
    )
    op.create_index("ix_predictions_image_id", "predictions", ["image_id"])

    op.create_table(
        "conversations",
        sa.Column("id", pg.UUID(as_uuid=True), primary_key=True),
        sa.Column("user_id", pg.UUID(as_uuid=True), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
        sa.Column("patient_id", pg.UUID(as_uuid=True), sa.ForeignKey("patients.id", ondelete="SET NULL")),
        sa.Column("title", sa.String(200), nullable=False),
        _ts(),
    )
    op.create_index("ix_conversations_user_id", "conversations", ["user_id"])

    op.create_table(
        "messages",
        sa.Column("id", pg.UUID(as_uuid=True), primary_key=True),
        sa.Column("conversation_id", pg.UUID(as_uuid=True),
                  sa.ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False),
        sa.Column("role", sa.String(16), nullable=False),
        sa.Column("content", sa.Text, nullable=False),
        sa.Column("citations", pg.JSONB),
        sa.Column("meta", pg.JSONB),
        _ts(),
    )
    op.create_index("ix_messages_conversation_id", "messages", ["conversation_id"])

    op.create_table(
        "audit_logs",
        sa.Column("id", sa.BigInteger, primary_key=True, autoincrement=True),
        sa.Column("user_id", pg.UUID(as_uuid=True)),
        sa.Column("action", sa.String(64), nullable=False),
        sa.Column("resource_type", sa.String(64), nullable=False),
        sa.Column("resource_id", sa.String(64)),
        sa.Column("ip", sa.String(64)),
        sa.Column("meta", pg.JSONB),
        _ts(),
    )
    op.create_index("ix_audit_logs_user_id", "audit_logs", ["user_id"])
    # Append-only: the application role may insert but never rewrite history.
    op.execute("""
        CREATE OR REPLACE FUNCTION audit_logs_immutable() RETURNS trigger AS $$
        BEGIN RAISE EXCEPTION 'audit_logs is append-only'; END; $$ LANGUAGE plpgsql;
    """)
    op.execute("""
        CREATE TRIGGER trg_audit_logs_immutable BEFORE UPDATE OR DELETE ON audit_logs
        FOR EACH ROW EXECUTE FUNCTION audit_logs_immutable();
    """)


def downgrade() -> None:
    for t in ["audit_logs", "messages", "conversations", "predictions", "medical_images", "chunks",
              "documents", "care_team", "patients", "users"]:
        op.drop_table(t)
    op.execute("DROP FUNCTION IF EXISTS audit_logs_immutable")
    job_status.drop(op.get_bind(), checkfirst=True)
    role.drop(op.get_bind(), checkfirst=True)
