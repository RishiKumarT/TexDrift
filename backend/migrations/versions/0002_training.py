from alembic import op
import sqlalchemy as sa

revision = "0002_training"
down_revision = "0001_datasets"


def upgrade():
    op.create_table(
        "training_runs",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("status", sa.String(24), nullable=False),
        sa.Column("origin", sa.String(16), nullable=False),
        sa.Column("config", sa.JSON, nullable=False),
        sa.Column("evidence", sa.JSON),
        sa.Column("error", sa.String(500)),
    )
    deployment = op.create_table(
        "deployment",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("run_id", sa.String(36), sa.ForeignKey("training_runs.id")),
        sa.Column("generation", sa.Integer, nullable=False),
    )
    op.bulk_insert(deployment, [{"id": 1, "generation": 0}])


def downgrade():
    op.drop_table("deployment")
    op.drop_table("training_runs")

