import sqlalchemy as sa
from alembic import op

revision = "0006_adaptation_jobs"
down_revision = "0005_adaptation"


def upgrade():
    op.create_table(
        "adaptation_jobs",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("decision_id", sa.String(36), sa.ForeignKey("adaptation_approvals.decision_id"),
                  unique=True, nullable=False),
        sa.Column("state", sa.String(24), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("contract", sa.JSON, nullable=False),
        sa.Column("package", sa.JSON),
        sa.Column("error", sa.String(500)),
    )


def downgrade():
    op.drop_table("adaptation_jobs")

