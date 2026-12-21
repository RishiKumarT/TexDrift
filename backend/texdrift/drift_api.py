import json
import time
from pathlib import Path
from uuid import UUID

from fastapi import APIRouter, HTTPException
from sqlalchemy import ForeignKey, Integer, JSON, String, select
from sqlalchemy.orm import Mapped, mapped_column

from .db import Base, Session
from .drift_engine import ALGORITHMS, PROFILES, analyze, digest, fit
from .drift_performance import class_audit
from .drift_policy import frozen_policy
from .drift_revision import OPTIONS, REVISION, SIGNALS, analyze_revision, fit_revision
from .model_store import MODEL_ROOT
from .replay_store import ReplayEvent, ReplayReference, ReplaySession, development_manifest

router = APIRouter(prefix="/api/v1/drift")
CALIBRATION = MODEL_ROOT / "drift-calibration.json"
REVISED_ROOT = MODEL_ROOT / "drift-revision"


class DriftAnalysis(Base):
    __tablename__ = "drift_analyses"

    session_id: Mapped[str] = mapped_column(String(36), ForeignKey("replay_sessions.id"), primary_key=True)
    frontier: Mapped[int] = mapped_column(Integer, nullable=False)
    config: Mapped[dict] = mapped_column(JSON, nullable=False)
    report: Mapped[dict] = mapped_column(JSON, nullable=False)


def rows(db, session_id, *, plan=None, manifest=None):
    result = [{"sequence": e.sequence, "processed_at": e.processed_at.isoformat(),
             "observation": e.observation, "label_release_sequence": e.release_sequence,
             "released_at": e.released_at.isoformat() if e.released_at else None,
             "performance": e.performance if e.released_at else None}
            for e in db.scalars(select(ReplayEvent).where(ReplayEvent.session_id == session_id)
                                .order_by(ReplayEvent.sequence))]
    if plan is not None and any(row["performance"] for row in result):
        _, _, records = development_manifest(manifest)
        boxes = {record["id"]: record["boxes"] for record in records}
        for event in result:
            if event["performance"]:
                sample = plan[event["sequence"] - 1]["sample"]
                if sample not in boxes:
                    raise ValueError("Released label is outside the verified development manifest")
                event["performance"] = {**event["performance"], "by_class": class_audit(
                    event["observation"]["predictions"], boxes[sample]
                )}
    return result


def reference_fit(db, reference_id):
    ref = db.get(ReplayReference, reference_id)
    if ref is None:
        raise ValueError("A fitted P3 reference is required")
    return fit({"id": ref.id, "visual": ref.visual, "prediction": ref.prediction,
                "provenance": ref.provenance}, rows(db, ref.id))


def revised_reference_fit(db, reference_id):
    ref, job = db.get(ReplayReference, reference_id), db.get(ReplaySession, reference_id)
    if ref is None or job is None:
        raise ValueError("A fitted P3 reference is required")
    return fit_revision({"id": ref.id, "visual": ref.visual, "prediction": ref.prediction,
                         "provenance": ref.provenance}, rows(
                             db, ref.id, plan=job.plan, manifest=ref.provenance["manifest_sha256"]
                         ))


def config_for(reference):
    if reference.get("revision") == REVISION:
        approved = operational_policy()
        reference_digest = digest(reference)
        compatible = (reference_digest == approved["reference_digest"]
                      and reference["manifest_sha256"] == approved["manifest_sha256"])
        policy = approved["policy"] if compatible else None
        return {"reference": reference, "source_reference_digest": reference_digest,
                "revision": REVISION, "settings": approved["settings"], "policy": policy,
                "policy_status": "approved" if policy else "insufficient_evidence",
                "policy_id": approved["id"] if compatible else None,
                "calibration_id": approved["history_sha256"]["drift-calibration.json"] if compatible else None}
    config = {"reference": reference, "source_reference_digest": digest(reference),
              "profile": "conservative", "policy": "PageHinkley", "calibration_id": None}
    if CALIBRATION.exists():
        record = json.loads(CALIBRATION.read_bytes())
        if record["reference_digest"] == digest(reference):
            if record["profile"] not in PROFILES or record["policy"] not in ALGORITHMS:
                raise ValueError("Invalid calibration detector settings")
            config.update(profile=record["profile"], policy=record["policy"], calibration_id=digest(record))
            for key, floor in record["floors"].items():
                config["reference"]["parameters"][key]["floor"] = floor
    return config


def analyze_snapshot(events, config, session_id):
    if config.get("revision") == REVISION:
        return analyze_revision(events, config["reference"], session_id=session_id,
                                settings=config["settings"], policy=config["policy"])
    return analyze(events, config["reference"], session_id=session_id,
                   profile=config["profile"], policy=config["policy"])


@router.post("/sessions/{session_id}/refresh")
def refresh(session_id: UUID, revision: bool = True):
    sid = str(session_id)
    with Session.begin() as db:
        session = db.get(ReplaySession, sid, with_for_update=True)
        if not session:
            raise HTTPException(404, "Replay session not found")
        if not session.reference_id:
            raise HTTPException(409, "Select a fitted reference when creating the replay")
        cached = db.get(DriftAnalysis, sid)
        if cached and cached.frontier == session.position:
            return cached.report
        try:
            fit_reference = revised_reference_fit if revision else reference_fit
            current = fit_reference(db, session.reference_id) if not cached else None
            if current and current["manifest_sha256"] != session.config["manifest_sha256"]:
                raise ValueError("Monitoring reference manifest differs")
            config = cached.config if cached else config_for(current)
            started = time.perf_counter()
            events = (rows(db, sid, plan=session.plan, manifest=session.config["manifest_sha256"])
                      if config.get("revision") == REVISION else rows(db, sid))
            report = analyze_snapshot(events, config, sid)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
        report["analysis_ms"] = (time.perf_counter() - started) * 1000
        report["calibration_id"] = config["calibration_id"]
        if config.get("revision") == REVISION:
            report.update(policy_id=config.get("policy_id"), policy_status=config.get("policy_status", "historical"))
        report["reference_digest"] = config["source_reference_digest"]
        report["reference_parameters"] = config["reference"]["parameters"]
        report["detector_configuration"] = ({a: OPTIONS[a][v] for a, v in config["settings"].items()}
                                            if config.get("revision") == REVISION else PROFILES[config["profile"]])
        if cached:
            cached.frontier, cached.report = session.position, report
        else:
            db.add(DriftAnalysis(session_id=sid, frontier=session.position, config=config, report=report))
        return report


@router.get("/sessions/{session_id}")
def get_report(session_id: UUID):
    with Session() as db:
        report = db.get(DriftAnalysis, str(session_id))
        if not report:
            raise HTTPException(404, "No persisted drift analysis")
        return report.report


@router.get("/policy")
def operational_policy():
    record = frozen_policy()
    settings = record["settings"]
    if (record["engine_revision"] != REVISION or set(settings) != set(ALGORITHMS)
            or any(value not in OPTIONS[algorithm] for algorithm, value in settings.items())
            or record["floors"] != {signal: floor for signal, (_, _, floor) in SIGNALS.items()}):
        raise ValueError("P4 frozen detector settings differ from the running engine")
    return {**record, "status": "approved" if record["policy"] else "insufficient_evidence",
            "comparators": [algorithm for algorithm in ALGORITHMS if algorithm != record["policy"]],
            "label_audit_operational": True}


@router.get("/comparison")
def comparison():
    revised = REVISED_ROOT / "drift-experiment.json"
    if revised.exists():
        report = json.loads(revised.read_bytes())
        return {"calibration": report["calibration"], "summary": report["revised_summary"],
                "assessment": report["dashboard_cases"], "baseline_summary": report["original_summary"],
                "operational_policy": operational_policy()}
    file = Path(MODEL_ROOT) / "drift-experiment.json"
    if not file.exists():
        raise HTTPException(404, "No completed development experiment")
    report = json.loads(file.read_bytes())
    fields = ("scenario", "seed", "onset", "results", "analysis_ms")
    return {"calibration": report["calibration"], "summary": report["summary"],
            "assessment": [{key: case[key] for key in fields} for case in report["assessment"]]}

