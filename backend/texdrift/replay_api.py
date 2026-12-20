import io
import logging
from uuid import UUID, uuid4

import numpy as np
from fastapi import APIRouter, HTTPException, Query, Response
from sqlalchemy import select

from .db import Dataset, Session
from .model_api import decode_image
from .replay_jobs import execute_replay
from .replay_logic import ReplayConfig, development_cohorts, plan_stream, transform
from .replay_store import (ReplayEvent, ReplayReference, ReplaySession, development_manifest,
                           transition, verified_image)
from .training_data import DATASET_ID

router = APIRouter(prefix="/api/v1/replay")
logger = logging.getLogger(__name__)
TRANSITIONS = {"start": {"created"}, "resume": {"paused"}, "pause": {"queued", "running"},
               "stop": {"created", "queued", "running", "paused"}}


def job_snapshot(job):
    return {"id": job.id, "status": job.status, "config": job.config, "position": job.position,
            "remaining": len(job.plan) - job.position, "total": len(job.plan), "history": job.history,
            "reference_id": job.reference_id, "error": job.error, "started_at": job.started_at,
            "completed_at": job.completed_at}


def find(db, session_id, lock=False):
    job = db.get(ReplaySession, str(session_id), with_for_update=lock)
    if job is None:
        raise HTTPException(404, "Replay session not found")
    return job


def create_job(config, reference_id=None, reference_fit=False):
    try:
        _, digest, rows = development_manifest()
        clean, holdout = development_cohorts(rows)
        if reference_fit:
            config = ReplayConfig(count=len(clean), label_delay=0)
        plan = plan_stream(clean if reference_fit else holdout, config)
    except (OSError, ValueError) as exc:
        raise HTTPException(422, str(exc)) from exc
    with Session.begin() as db:
        dataset = db.get(Dataset, DATASET_ID)
        if (dataset is None or dataset.status != "ready"
                or dataset.report["partitions"]["development"]["manifest_sha256"] != digest):
            raise HTTPException(409, "Verified development dataset is unavailable")
        if reference_id:
            ref = db.get(ReplayReference, str(reference_id))
            if not ref or ref.provenance["manifest_sha256"] != digest:
                raise HTTPException(422, "Reference must use the same verified development manifest")
        settings = config.model_dump()
        settings.update(dataset_id=DATASET_ID, manifest_sha256=digest, reference_fit=reference_fit, simulated=True)
        settings["expected_shift"] = {
            "stable": "none", "class_mix": "label-distribution", "fabric_appearance": "capture-group",
        }.get(config.scenario, "input-photometric")
        settings["intended_onset"] = None if config.scenario == "stable" else config.onset
        settings["shift_frames"] = 0 if config.scenario == "stable" else config.count - config.onset + 1
        job = ReplaySession(id=str(uuid4()), position=0, config=settings, plan=plan, history=[],
                            reference_id=str(reference_id) if reference_id else None)
        transition(job, "created")
        db.add(job)
    return job_snapshot(job)


@router.post("/sessions", status_code=201)
def create(config: ReplayConfig, reference_id: UUID | None = None):
    return create_job(config, reference_id)


@router.post("/references", status_code=201)
def create_reference():
    return create_job(ReplayConfig(), reference_fit=True)


@router.get("/sessions")
def sessions():
    with Session() as db:
        return [job_snapshot(job) for job in db.scalars(select(ReplaySession).limit(100))]


@router.get("/sessions/{session_id}")
def session_detail(session_id: UUID):
    with Session() as db:
        return job_snapshot(find(db, session_id))


@router.get("/sessions/{session_id}/plan")
def replay_plan(session_id: UUID):
    """Simulation control plane. Monitoring consumes /events separately."""
    with Session() as db:
        job = find(db, session_id)
        return {"configuration": job.config, "ordered_samples": job.plan}


@router.post("/sessions/{session_id}/{action}", status_code=202)
def change_state(session_id: UUID, action: str):
    if action not in TRANSITIONS:
        raise HTTPException(404, "Unknown replay action")
    with Session.begin() as db:
        job = find(db, session_id, lock=True)
        if job.status not in TRANSITIONS[action]:
            raise HTTPException(409, f"Cannot {action} a {job.status} replay")
        token = str(uuid4()) if action in ("start", "resume") else None
        job.token = token
        transition(job, "queued" if token else {"pause": "paused", "stop": "stopped"}[action])
    if token:
        try:
            execute_replay.apply_async(args=[str(session_id), token], retry=False)
        except Exception as exc:
            logger.exception("Replay dispatch failed session_id=%s", session_id)
            with Session.begin() as db:
                current = find(db, session_id, lock=True)
                if current.token == token and current.status == "queued":
                    current.token = None
                    transition(current, "paused")
            raise HTTPException(503, "Dispatch failed. Resume after the broker recovers.") from exc
    return job_snapshot(job)


@router.get("/sessions/{session_id}/events")
def events(session_id: UUID, after: int = Query(0, ge=0), limit: int = Query(30, ge=1, le=217),
           include_embeddings: bool = False):
    with Session() as db:
        find(db, session_id)
        records = db.scalars(select(ReplayEvent).where(
            ReplayEvent.session_id == str(session_id), ReplayEvent.sequence > after
        ).order_by(ReplayEvent.sequence).limit(limit))
        return [{
            "sequence": row.sequence, "processed_at": row.processed_at,
            "label_release_sequence": row.release_sequence, "label_released_at": row.released_at,
            "label_status": "available" if row.released_at else "pending",
            "performance": row.performance if row.released_at else None,
            **{key: value for key, value in row.observation.items() if include_embeddings or key != "embedding"},
        } for row in records]


@router.get("/sessions/{session_id}/frames/{sequence}")
def frame(session_id: UUID, sequence: int):
    with Session() as db:
        job = find(db, session_id)
        if not 1 <= sequence <= job.position:
            raise HTTPException(404, "Processed frame unavailable")
        entry = job.plan[sequence - 1]
    try:
        root, _, _ = development_manifest(job.config["manifest_sha256"])
        image = transform(decode_image(verified_image(root, entry)), entry)
    except (OSError, ValueError) as exc:
        raise HTTPException(409, "Replay data integrity check failed") from exc
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return Response(buffer.getvalue(), media_type="image/png")


@router.get("/references")
def references():
    with Session() as db:
        return [{"id": ref.id, "created_at": ref.created_at, "provenance": ref.provenance,
                 "visual": ref.visual, "prediction": ref.prediction}
                for ref in db.scalars(select(ReplayReference))]


@router.get("/sessions/{session_id}/performance")
def performance(session_id: UUID):
    with Session() as db:
        find(db, session_id)
        rows = list(db.scalars(select(ReplayEvent).where(
            ReplayEvent.session_id == str(session_id)).order_by(ReplayEvent.sequence)))
    # Exclude the first frame from steady-state timings when enough measurements exist.
    warm = rows[1:] if len(rows) > 1 else rows
    clocks = [row.processed_at for row in rows]
    elapsed = (clocks[-1] - clocks[0]).total_seconds() if len(clocks) > 1 else 0
    return {"frames": len(rows), "observed_fps": (len(rows) - 1) / elapsed if elapsed > 0 else None,
            "timings_ms": {key: {
                "p50": float(np.median([r.observation["timing_ms"][key] for r in warm])),
                "p95": float(np.quantile([r.observation["timing_ms"][key] for r in warm], .95)),
            } for key in warm[0].observation["timing_ms"]} if warm else {}}

