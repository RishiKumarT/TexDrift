import json
import re
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import DateTime, ForeignKey, Integer, JSON, String
from sqlalchemy.orm import Mapped, mapped_column

from .db import ARTIFACT_ROOT, Base
from .training_data import DATASET_ID, sha


class ReplaySession(Base):
    __tablename__ = "replay_sessions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    status: Mapped[str] = mapped_column(String(16), nullable=False)
    token: Mapped[str | None] = mapped_column(String(36))
    position: Mapped[int] = mapped_column(Integer, nullable=False)
    config: Mapped[dict] = mapped_column(JSON, nullable=False)
    plan: Mapped[list] = mapped_column(JSON, nullable=False)
    history: Mapped[list] = mapped_column(JSON, nullable=False)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    error: Mapped[str | None] = mapped_column(String(500))
    reference_id: Mapped[str | None] = mapped_column(String(36))


class ReplayEvent(Base):
    __tablename__ = "replay_events"

    session_id: Mapped[str] = mapped_column(ForeignKey("replay_sessions.id"), primary_key=True)
    sequence: Mapped[int] = mapped_column(Integer, primary_key=True)
    processed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    release_sequence: Mapped[int] = mapped_column(Integer, nullable=False)
    released_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    performance: Mapped[dict | None] = mapped_column(JSON)
    observation: Mapped[dict] = mapped_column(JSON, nullable=False)


class ReplayReference(Base):
    __tablename__ = "replay_references"

    id: Mapped[str] = mapped_column(ForeignKey("replay_sessions.id"), primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    provenance: Mapped[dict] = mapped_column(JSON, nullable=False)
    visual: Mapped[dict] = mapped_column(JSON, nullable=False)
    prediction: Mapped[dict] = mapped_column(JSON, nullable=False)


def now():
    return datetime.now(timezone.utc)


def transition(session, status):
    stamp = now()
    session.history = [*session.history, {"status": status, "at": stamp.isoformat()}]
    session.status = status
    if status in {"complete", "stopped", "failed"}:
        session.completed_at = stamp


def development_manifest(expected=None):
    root = ARTIFACT_ROOT / DATASET_ID
    file = root / "development.json"
    identity = sha(file)
    if expected and expected != identity:
        raise ValueError("Development manifest checksum changed")
    rows = json.loads(file.read_bytes())
    if any(row["partition"] != "development" or not re.fullmatch(
        rf"images/development/{row['id']}\.(jpg|jpeg|png)", row["image"]
    ) or not re.fullmatch(r"[a-f0-9]{24}", row["id"]) for row in rows):
        raise ValueError("Development manifest includes an invalid path or partition")
    return root, identity, rows


def verified_image(root, entry):
    import hashlib

    path = (root / Path(entry["image"])).resolve()
    if not path.is_relative_to((root / "images/development").resolve()):
        raise ValueError("Replay input is outside the development cohort")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != entry["sha256"]:
        raise ValueError("Replay source image checksum changed")
    return raw

