import json
import os
import re
from math import isfinite
from pathlib import Path
from uuid import UUID, uuid4

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy import select

from .adaptation_evidence import project, released_support, validate_released_support
from .adaptation_jobs_store import AdaptationJob
from .adaptation_policy import MODEL_ACTIONS, POLICY_ID, POLICY_VERSION, PolicyConfig, capacity, decide, spend
from .adaptation_store import AdaptationApproval, AdaptationDecision, AdaptationLabel
from .db import ARTIFACT_ROOT, Dataset, Session
from .drift_api import DriftAnalysis
from .drift_engine import digest, timestamp
from .model_store import Deployment, TrainingRun
from .replay_store import ReplayEvent, ReplaySession, development_manifest, now
from .training_data import DATASET_ID, FROZEN, NAMES, sha

router = APIRouter(prefix="/api/v1/adaptation")
ANCHORS = json.loads(Path(__file__).with_name("adaptation_cost_anchors.json").read_bytes())
CONFIG = PolicyConfig.model_validate_json(os.getenv("ADAPTATION_POLICY_CONFIG") or "{}")


class ReleaseRequest(BaseModel):
    sample_ids: list[str] = Field(min_length=1, max_length=247)


def deployment(db, *, locked=False):
    active = db.get(Deployment, 1, with_for_update=locked)
    run = db.get(TrainingRun, active.run_id) if active and active.run_id else None
    if not run or not run.evidence:
        raise HTTPException(409, "An active validated model is required.")
    return {"model_id": run.id, "model_version": str(run.evidence["mlflow"]["version"]),
            "deployment_generation": active.generation,
            "checkpoint_sha256": run.evidence["checkpoint_sha256"]}


def catalog(db):
    dataset = db.get(Dataset, DATASET_ID)
    root = ARTIFACT_ROOT / DATASET_ID
    file = root / "adaptation.json"
    if not dataset or dataset.status != "ready" or not file.is_file():
        raise HTTPException(409, "Verified adaptation catalog is unavailable.")
    expected = dataset.report["partitions"]["adaptation"]["manifest_sha256"]
    if sha(file) != expected:
        raise HTTPException(409, "Adaptation catalog integrity check failed.")
    entries = json.loads(file.read_bytes())
    if any(row["partition"] != "adaptation" or not re.fullmatch(
        rf"images/adaptation/{row['id']}\.(jpg|jpeg|png)", row["image"]
    ) or not re.fullmatch(r"[a-f0-9]{24}", row["id"]) for row in entries):
        raise HTTPException(409, "Only verified adaptation samples are allowed.")
    return expected, {row["id"]: row for row in entries}


def settlements(db, cutoff=None):
    approval_ids = set(db.scalars(select(AdaptationApproval.decision_id)))
    completed = {}
    for run in db.scalars(select(TrainingRun).where(TrainingRun.status.in_(("ready", "rejected", "failed")))):
        receipt = (run.evidence or {}).get("adaptation_validation", {})
        key, stamp, actual = receipt.get("decision_id"), receipt.get("completed_at"), receipt.get("actual_resources")
        if (key in approval_ids and stamp and (cutoff is None or timestamp(stamp) <= cutoff)
                and isinstance(actual, dict) and all(
                    isinstance(actual.get(k), (int, float)) and isfinite(actual[k]) and actual[k] >= 0 for k in spend()
                )):
            completed.setdefault(key, []).append((run, receipt))
    return completed


def budgets(db, cutoff=None):
    labels = list(db.scalars(select(AdaptationLabel)))
    approvals = list(db.scalars(select(AdaptationApproval)))
    completed = settlements(db, cutoff)
    reserved = spend()
    used = spend(labels=sum(cutoff is None or timestamp(row.released_at.isoformat()) <= cutoff for row in labels))
    for item in approvals:
        if cutoff is not None and timestamp(item.approved_at.isoformat()) > cutoff:
            continue
        if item.decision_id in completed:
            for _, receipt in completed[item.decision_id]:
                for key in ("gpu_minutes", "cpu_minutes"):
                    used[key] += receipt["actual_resources"][key]
        else:
            for key, value in item.reservation.items():
                reserved[key] += value
    research_used, research_reserved = spend(), spend()
    for job in db.scalars(select(AdaptationJob).where(AdaptationJob.origin == "operator_research")):
        claim = job.research_reservation
        if not claim or (cutoff is not None and timestamp(claim["approved_at"]) > cutoff):
            continue
        receipt = job.research_resource_receipt
        if receipt and (cutoff is None or timestamp(receipt["completed_at"]) <= cutoff):
            target, amounts = research_used, receipt["actual_resources"]
        else:
            target, amounts = research_reserved, claim["resources"]
        for key in ("gpu_minutes", "cpu_minutes"):
            target[key] += amounts[key]
    if not any(research_used.values()) and not any(research_reserved.values()):
        return capacity(CONFIG, used, reserved)
    return {**capacity(CONFIG, {k: used[k] + research_used[k] for k in used},
                       {k: reserved[k] + research_reserved[k] for k in reserved}),
            "research": {"used": research_used, "reserved": research_reserved},
            "policy": {"used": used, "reserved": reserved}}

def adaptation_data(db, cutoff):
    manifest, inventory = catalog(db)
    ledger = list(db.scalars(select(AdaptationLabel).order_by(AdaptationLabel.sample_id)))
    released = [row for row in ledger if row.manifest_sha256 == manifest and row.sample_id in inventory
                and timestamp(row.released_at.isoformat()) <= cutoff]
    samples = []
    for entry in released:
        row = inventory[entry.sample_id]
        counts = [0] * len(NAMES)
        for box in row["boxes"]:
            counts[box[0]] += 1
        samples.append({"id": row["id"], "group": row["group"], "file_sha256": row["file_sha256"],
                        "released_at": timestamp(entry.released_at.isoformat()).isoformat(), "class_boxes": counts})
    dataset = db.get(Dataset, DATASET_ID)
    return {"dataset_id": DATASET_ID, "manifest_sha256": manifest, **released_support(samples, cutoff),
            "unreleased": len(inventory) - len(samples),
            "historical_manifests": {key: value[1] for key, value in FROZEN.items()},
            "historical_ready": all(dataset.report["partitions"][key]["manifest_sha256"] == value[1]
                                    for key, value in FROZEN.items()),
            "released_samples": samples}


def audit_sources(db, session, model, frontier, cutoff):
    try:
        _, _, rows = development_manifest(session.config["manifest_sha256"])
    except (OSError, ValueError) as exc:
        raise HTTPException(409, "Verified development replay evidence is unavailable.") from exc
    metadata = {row["id"]: row["group"] for row in rows}
    events = db.scalars(select(ReplayEvent).where(ReplayEvent.session_id == session.id,
                                                 ReplayEvent.sequence <= frontier,
                                                 ReplayEvent.released_at.is_not(None)).order_by(ReplayEvent.sequence))
    sources = {}
    for event in events:
        sample = session.plan[event.sequence - 1]["sample"]
        if sample not in metadata:
            raise HTTPException(409, "Audit sample is outside the approved development cohort.")
        if (event.release_sequence <= frontier and timestamp(event.released_at.isoformat()) <= cutoff
                and event.performance is not None
                and all(event.observation.get(k) == model[k] for k in (
                    "model_id", "model_version", "deployment_generation"
                ))):
            sources[event.sequence] = {"id": sample, "group": metadata[sample], "sequence": event.sequence,
                                       "released_at": event.released_at.isoformat()}
    return sources


def release_identity(data):
    # Compare immutable source identities across records written before per-image class totals.
    try:
        return data["manifest_sha256"], sorted(
            (sample["id"], sample["file_sha256"], sample["group"], sample["released_at"])
            for sample in data["released_samples"]
        )
    except (KeyError, TypeError) as exc:
        raise HTTPException(409, "Intervention is missing released sample provenance.") from exc


def history_for(db, session_id, frontier, model, evidence, cutoff):
    prior = list(db.scalars(select(AdaptationDecision).where(AdaptationDecision.session_id == session_id,
                                                             AdaptationDecision.frontier < frontier)))
    event_ids = {row["id"] for row in evidence["episodes"]}
    samples = release_identity(evidence["adaptation"])
    cooldown, duplicate, failed = False, False, []
    completed = settlements(db, cutoff)
    cooldown_frame = db.get(ReplayEvent, (session_id, max(1, frontier - CONFIG.cooldown_frames)))
    cooldown_since = timestamp(cooldown_frame.processed_at.isoformat()) if cooldown_frame else None
    for record in prior:
        saved = record.snapshot
        if saved["model"] != model or saved["selected_action"] not in MODEL_ACTIONS:
            continue
        approval = db.get(AdaptationApproval, record.id)
        linked = release_identity(saved["evidence"]["adaptation"]) == samples
        same_episode = bool(event_ids.intersection(saved["episode_ids"]))
        duplicate |= same_episode and (linked or frontier - record.frontier < CONFIG.cooldown_frames)
        if approval and timestamp(approval.approved_at.isoformat()) <= cutoff:
            cooldown |= frontier - record.frontier <= CONFIG.cooldown_frames
            for run, review in completed.get(record.id, []):
                cooldown |= (cooldown_since is not None and timestamp(review["completed_at"]) >= cooldown_since)
                if (run.status == "rejected" and review.get("independent_validation") is True
                        and linked and saved["selected_action"] == "FINE_TUNE"):
                    failed.append(run.id)
    pending = any(approval.decision_id not in completed and timestamp(approval.approved_at.isoformat()) <= cutoff
                  for approval in db.scalars(select(AdaptationApproval)))
    return {"cooldown": cooldown, "duplicate": duplicate and not failed,
            "pending": pending, "failed_fine_tune": bool(failed), "failed_run_ids": sorted(set(failed)),
            "prior_decision_ids": sorted(row.id for row in prior)}


def view(db, decision):
    approval = db.get(AdaptationApproval, decision.id)
    active = db.get(Deployment, 1)
    model = decision.snapshot["model"]
    stale = not active or active.run_id != model["model_id"] or active.generation != model["deployment_generation"]
    return {"id": decision.id, "session_id": decision.session_id, "frontier": decision.frontier,
            "decided_at": timestamp(decision.decided_at.isoformat()).isoformat(), **decision.snapshot, "stale": stale,
            "approval": {"approved_at": timestamp(approval.approved_at.isoformat()).isoformat(), "reservation": approval.reservation}
            if approval else None, "execution": "not_started", "validation": "not_started", "deployment": "unchanged"}


@router.get("/policy")
def policy():
    configuration = CONFIG.model_dump()
    return {"id": POLICY_ID, "version": POLICY_VERSION, "configuration": configuration,
            "configuration_digest": digest(configuration), "cost_anchors": ANCHORS, "class_names": NAMES, "mode": "recommendation_only"}


@router.get("/budgets")
def get_budgets():
    with Session() as db:
        return budgets(db)


@router.post("/labels/release")
def release_labels(body: ReleaseRequest):
    """Explicit local operator release of known, preannotated adaptation images."""
    with Session.begin() as db:
        deployment(db, locked=True)
        manifest, inventory = catalog(db)
        sample_ids = sorted(set(body.sample_ids))
        if any(sample not in inventory for sample in sample_ids):
            raise HTTPException(422, "Samples must belong to the verified adaptation partition.")
        existing = [db.get(AdaptationLabel, sample) for sample in sample_ids]
        if any(entry and entry.manifest_sha256 != manifest for entry in existing):
            raise HTTPException(409, "Previous label release belongs to another manifest.")
        missing = [sample for sample, entry in zip(sample_ids, existing) if not entry]
        if len(missing) > budgets(db)["remaining"]["labels"]:
            raise HTTPException(409, "Label capacity exceeded.")
        stamp = now()
        db.add_all([AdaptationLabel(sample_id=sample, manifest_sha256=manifest, released_at=stamp) for sample in missing])
        return {"new_releases": len(missing), "sample_ids": sample_ids, "manifest_sha256": manifest}


@router.post("/sessions/{session_id}/evaluate")
def evaluate(session_id: UUID):
    sid = str(session_id)
    with Session.begin() as db:
        model = deployment(db, locked=True)
        session = db.get(ReplaySession, sid, with_for_update=True)
        if session is None:
            raise HTTPException(404, "Replay session not found.")
        snapshot = db.get(DriftAnalysis, sid)
        if not snapshot or snapshot.frontier != session.position or not session.position:
            raise HTTPException(409, "Refresh monitoring at the current nonempty replay frontier first.")
        last = db.get(ReplayEvent, (sid, snapshot.frontier))
        if any(last.observation.get(key) != model[key] for key in ("model_id", "model_version", "deployment_generation")):
            raise HTTPException(409, "The decision frontier does not use the active deployment generation.")
        cutoff = timestamp(last.processed_at.isoformat())
        # Retrying a frontier returns its original as-of recommendation, even after later approvals.
        fingerprint = digest({"session": sid, "frontier": snapshot.frontier, "model": model, "policy": policy()})
        existing = db.scalar(select(AdaptationDecision).where(AdaptationDecision.fingerprint == fingerprint))
        if existing:
            return view(db, existing)
        evidence = project(snapshot.report, model, snapshot.frontier,
                           audit_sources(db, session, model, snapshot.frontier, cutoff),
                           snapshot.config["reference"].get("class_performance", []))
        try:
            evidence["adaptation"] = adaptation_data(db, cutoff)
            validate_released_support(evidence["adaptation"], cutoff)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
        evidence["history"] = history_for(db, sid, snapshot.frontier, model, evidence, cutoff)
        evidence["reliability"] = None  # P4 retains filtered detections, not a disjoint threshold sweep.
        budget = budgets(db, cutoff)
        outcome = decide(evidence, CONFIG, budget, ANCHORS)
        payload = {**outcome, "model": model, "frontier_at": cutoff.isoformat(),
                   "episode_ids": [episode["id"] for episode in evidence["episodes"]],
                   "policy": policy(), "budget": budget, "evidence": evidence}
        decision = AdaptationDecision(id=str(uuid4()), fingerprint=fingerprint, session_id=sid,
                                      frontier=snapshot.frontier, decided_at=now(), snapshot=payload)
        db.add(decision)
        return view(db, decision)


@router.get("/decisions")
def decisions(session_id: UUID | None = None, limit: int = Query(20, ge=1, le=100)):
    stmt = select(AdaptationDecision).order_by(AdaptationDecision.decided_at.desc(), AdaptationDecision.id).limit(limit)
    if session_id:
        stmt = stmt.where(AdaptationDecision.session_id == str(session_id))
    with Session() as db:
        return [view(db, record) for record in db.scalars(stmt)]


@router.get("/decisions/{decision_id}")
def decision_detail(decision_id: UUID):
    with Session() as db:
        record = db.get(AdaptationDecision, str(decision_id))
        if record is None:
            raise HTTPException(404, "Adaptation decision not found.")
        return view(db, record)


@router.post("/decisions/{decision_id}/approve")
def approve(decision_id: UUID):
    with Session.begin() as db:
        model = deployment(db, locked=True)
        record = db.get(AdaptationDecision, str(decision_id))
        if record is None:
            raise HTTPException(404, "Adaptation decision not found.")
        saved = record.snapshot
        if saved["model"] != model:
            raise HTTPException(409, "Decision belongs to a stale deployment generation.")
        if db.get(AdaptationApproval, record.id):
            return view(db, record)
        action = saved["selected_action"]
        if action not in MODEL_ACTIONS or saved["state"] != "recommended":
            raise HTTPException(409, "Only a model intervention recommendation can be approved.")
        completed = settlements(db)
        if any(item.decision_id not in completed for item in db.scalars(select(AdaptationApproval))):
            raise HTTPException(409, "An approved intervention already holds a reservation.")
        session = db.get(ReplaySession, record.session_id, with_for_update=True)
        if session.position != record.frontier:
            raise HTTPException(409, "Replay advanced. Evaluate the current frontier before approval.")
        cutoff = timestamp(saved["frontier_at"])
        try:
            pinned = saved["evidence"]["adaptation"]
            validate_released_support(pinned, cutoff)
            current = adaptation_data(db, cutoff)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
        if current != pinned:
            raise HTTPException(409, "Released adaptation provenance differs from the recommendation.")
        cost = saved["options"][action]["estimate"]["resources"]
        current_budget = budgets(db)
        if any(current_budget.get("research", {}).get("reserved", {}).values()):
            raise HTTPException(409, "An operator research job already holds a resource reservation.")
        remaining = current_budget["remaining"]
        if any(cost[key] > remaining[key] for key in cost):
            raise HTTPException(409, "Current resource capacity no longer covers this recommendation.")
        db.add(AdaptationApproval(decision_id=record.id, approved_at=now(), reservation=cost))
        db.flush()
        return view(db, record)

