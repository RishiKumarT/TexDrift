from datetime import datetime
from hashlib import sha256

from sqlalchemy import CheckConstraint, DateTime, ForeignKey, JSON, String
from sqlalchemy.orm import Mapped, mapped_column

from .db import Base
from .training_data import json_bytes

TRANSITIONS = {
    "preparing": {"ready", "failed"}, "failed": {"preparing"},
    "ready": {"external_execution", "cpu_queued", "failed"}, "external_execution": {"result_imported", "failed"},
    "cpu_queued": {"cpu_running", "failed"}, "cpu_running": {"validating", "failed"},
    "result_imported": {"validating", "failed"}, "validating": {"completed", "rejected", "failed"},
    "completed": set(), "rejected": set(),
}


class AdaptationJob(Base):
    __tablename__ = "adaptation_jobs"
    __table_args__ = (CheckConstraint(
        "(origin = 'policy' AND decision_id IS NOT NULL) OR (origin = 'operator_research' AND decision_id IS NULL)",
        name="ck_adaptation_job_origin",
    ),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    decision_id: Mapped[str | None] = mapped_column(ForeignKey("adaptation_approvals.decision_id"), unique=True)
    origin: Mapped[str] = mapped_column(String(32), default="policy", server_default="policy", nullable=False)
    research_reservation: Mapped[dict | None] = mapped_column(JSON(none_as_null=True))
    research_resource_receipt: Mapped[dict | None] = mapped_column(JSON(none_as_null=True))
    state: Mapped[str] = mapped_column(String(24), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    contract: Mapped[dict] = mapped_column(JSON, nullable=False)
    package: Mapped[dict | None] = mapped_column(JSON)
    error: Mapped[str | None] = mapped_column(String(500))


def transition(job, state):
    if state not in TRANSITIONS[job.state]:
        raise ValueError(f"Invalid job transition: {job.state} to {state}")
    if state in ("external_execution", "cpu_queued") and job.origin == "operator_research":
        approval = job.research_reservation or {}
        contract_sha256 = sha256(json_bytes(job.contract)).hexdigest()
        if (not approval.get("execution_authorization_id") or not approval.get("approved_at")
                or approval.get("contract_sha256") != contract_sha256
                or approval.get("package_sha256") != (job.package or {}).get("sha256")
                or not approval.get("resources")):
            raise ValueError("Research execution requires a separate package-bound approval and reservation")
    job.state = state
