from alembic import op
import sqlalchemy as sa

revision = "0001_datasets"
down_revision = None


def upgrade():
    op.create_table(
        "datasets",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("spec", sa.JSON(), nullable=False),
        sa.Column("report", sa.JSON()),
        sa.Column("error", sa.String(500)),
    )


def downgrade():
    op.drop_table("datasets")
