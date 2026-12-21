import sqlalchemy as sa
from alembic import op

revision = "0007_research_jobs"
down_revision = "0006_adaptation_jobs"


def upgrade():
    with op.batch_alter_table("adaptation_jobs") as table:
        table.alter_column("decision_id", existing_type=sa.String(36), nullable=True)
        table.add_column(sa.Column("origin", sa.String(32), server_default="policy", nullable=False))
        table.add_column(sa.Column("research_reservation", sa.JSON(), nullable=True))
        table.add_column(sa.Column("research_resource_receipt", sa.JSON(), nullable=True))
        table.create_check_constraint(
            "ck_adaptation_job_origin",
            "(origin = 'policy' AND decision_id IS NOT NULL) OR "
            "(origin = 'operator_research' AND decision_id IS NULL)",
        )


def downgrade():
    with op.batch_alter_table("adaptation_jobs") as table:
        table.drop_constraint("ck_adaptation_job_origin", type_="check")
        table.drop_column("research_resource_receipt")
        table.drop_column("research_reservation")
        table.drop_column("origin")
        table.alter_column("decision_id", existing_type=sa.String(36), nullable=False)

