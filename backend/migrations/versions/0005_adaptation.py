import sqlalchemy as sa
from alembic import op

revision = "0005_adaptation"
down_revision = "0004_drift"


def upgrade():
    op.create_table(
        "adaptation_labels",
        sa.Column("sample_id", sa.String(24), primary_key=True),
        sa.Column("manifest_sha256", sa.String(64), nullable=False),
        sa.Column("released_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_table(
        "adaptation_decisions",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("fingerprint", sa.String(64), unique=True, nullable=False),
        sa.Column("session_id", sa.String(36), sa.ForeignKey("replay_sessions.id"), nullable=False),
        sa.Column("frontier", sa.Integer, nullable=False),
        sa.Column("decided_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("snapshot", sa.JSON, nullable=False),
    )
    op.create_table(
        "adaptation_approvals",
        sa.Column("decision_id", sa.String(36), sa.ForeignKey("adaptation_decisions.id"), primary_key=True),
        sa.Column("approved_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("reservation", sa.JSON, nullable=False),
    )


def downgrade():
    op.drop_table("adaptation_approvals")
    op.drop_table("adaptation_decisions")
    op.drop_table("adaptation_labels")

