from alembic import op
import sqlalchemy as sa

revision = "0003_replay"
down_revision = "0002_training"


def upgrade():
    op.create_table(
        "replay_sessions",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("token", sa.String(36)),
        sa.Column("position", sa.Integer, nullable=False),
        sa.Column("config", sa.JSON, nullable=False),
        sa.Column("plan", sa.JSON, nullable=False),
        sa.Column("history", sa.JSON, nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True)),
        sa.Column("completed_at", sa.DateTime(timezone=True)),
        sa.Column("error", sa.String(500)),
        sa.Column("reference_id", sa.String(36)),
    )
    op.create_table(
        "replay_events",
        sa.Column("session_id", sa.String(36), sa.ForeignKey("replay_sessions.id"), primary_key=True),
        sa.Column("sequence", sa.Integer, primary_key=True),
        sa.Column("processed_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("release_sequence", sa.Integer, nullable=False),
        sa.Column("released_at", sa.DateTime(timezone=True)),
        sa.Column("performance", sa.JSON),
        sa.Column("observation", sa.JSON, nullable=False),
    )
    op.create_table(
        "replay_references",
        sa.Column("id", sa.String(36), sa.ForeignKey("replay_sessions.id"), primary_key=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("provenance", sa.JSON, nullable=False),
        sa.Column("visual", sa.JSON, nullable=False),
        sa.Column("prediction", sa.JSON, nullable=False),
    )


def downgrade():
    op.drop_table("replay_references")
    op.drop_table("replay_events")
    op.drop_table("replay_sessions")

