import sqlalchemy as sa
from alembic import op

revision = "0008_deployment_history"
down_revision = "0007_research_jobs"


def upgrade():
    op.create_table(
        "deployment_history",
        sa.Column("generation", sa.Integer(), primary_key=True),
        sa.Column("previous_run_id", sa.String(36), sa.ForeignKey("training_runs.id"), nullable=False),
        sa.Column("run_id", sa.String(36), sa.ForeignKey("training_runs.id"), nullable=False),
        sa.Column("action", sa.String(12), nullable=False),
        sa.Column("reason", sa.String(500), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )


def downgrade():
    op.drop_table("deployment_history")

