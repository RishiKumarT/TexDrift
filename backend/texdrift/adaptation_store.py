from datetime import datetime

from sqlalchemy import DateTime, ForeignKey, Integer, JSON, String
from sqlalchemy.orm import Mapped, mapped_column

from .db import Base


class AdaptationLabel(Base):
    __tablename__ = "adaptation_labels"

    sample_id: Mapped[str] = mapped_column(String(24), primary_key=True)
    manifest_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    released_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class AdaptationDecision(Base):
    __tablename__ = "adaptation_decisions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    fingerprint: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    session_id: Mapped[str] = mapped_column(ForeignKey("replay_sessions.id"), nullable=False)
    frontier: Mapped[int] = mapped_column(Integer, nullable=False)
    decided_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    snapshot: Mapped[dict] = mapped_column(JSON, nullable=False)


class AdaptationApproval(Base):
    __tablename__ = "adaptation_approvals"

    decision_id: Mapped[str] = mapped_column(ForeignKey("adaptation_decisions.id"), primary_key=True)
    approved_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    reservation: Mapped[dict] = mapped_column(JSON, nullable=False)

