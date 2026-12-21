from alembic import op
import sqlalchemy as sa

revision = "0004_drift"
down_revision = "0003_replay"


def upgrade():
    op.create_table(
        "drift_analyses",
        sa.Column("session_id", sa.String(36), sa.ForeignKey("replay_sessions.id"), primary_key=True),
        sa.Column("frontier", sa.Integer, nullable=False),
        sa.Column("config", sa.JSON, nullable=False),
        sa.Column("report", sa.JSON, nullable=False),
    )


def downgrade():
    op.drop_table("drift_analyses")

