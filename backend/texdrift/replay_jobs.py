import logging
import time

import numpy as np
from sqlalchemy import select, update

from .db import Session
from .model_api import decode_image, inspect_pixels
from .replay_logic import prediction_signals, score_predictions, transform
from .replay_store import (ReplayEvent, ReplayReference, ReplaySession, development_manifest,
                           now, transition, verified_image)
from .tasks import celery
from .visual_encoder import centroid_distance, distributions, scalar_visual, visual_features

logger = logging.getLogger(__name__)


def frame_observation(root, entry, reference):
    start = time.perf_counter()
    pixels = transform(decode_image(verified_image(root, entry)), entry)
    loaded = time.perf_counter()
    prediction = inspect_pixels(pixels)
    predicted = time.perf_counter()
    embedding, identity, encoding_ms = visual_features(pixels)
    encoded = time.perf_counter()
    visual = scalar_visual(pixels)
    compatible = reference is not None and reference.visual["encoder"] == identity
    visual["centroid_distance"] = centroid_distance(
        embedding, reference.visual["centroid"]
    ) if compatible else None
    signals = prediction_signals(prediction["predictions"])
    signals["inference_ms"] = prediction["inference_ms"]
    return {**prediction, "embedding": embedding, "encoder": identity, "visual": visual,
            "signals": signals, "logical_seconds": entry["logical_seconds"],
            "timing_ms": {"load_transform": (loaded - start) * 1000,
                          "detector_wall": (predicted - loaded) * 1000, "encoder": encoding_ms,
                          "signals": (time.perf_counter() - encoded) * 1000}}


def release_labels(db, session_id, frontier, plan, annotations):
    stamp = now()
    due = db.scalars(select(ReplayEvent).where(
        ReplayEvent.session_id == session_id, ReplayEvent.released_at.is_(None),
        ReplayEvent.release_sequence <= frontier,
    ).order_by(ReplayEvent.sequence))
    for event in due:
        labels = annotations[plan[event.sequence - 1]["sample"]]
        event.performance = score_predictions(event.observation["predictions"], labels)
        event.released_at = stamp


def fit_reference(events, manifest_sha, plan):
    if not events:
        raise ValueError("Reference needs observations")
    records = [event.observation for event in events]
    first = records[0]
    identity = first["encoder"]
    attribution = {key: first[key] for key in ("model_id", "model_version", "deployment_generation", "imgsz")}
    if any(row["encoder"] != identity or any(row[key] != value for key, value in attribution.items())
           for row in records):
        raise ValueError("Reference run spans different encoders or deployments")
    matrix = np.asarray([row["embedding"] for row in records], dtype=np.float64)
    center = matrix.mean(axis=0)
    norm = np.linalg.norm(center)
    if not norm or not np.isfinite(matrix).all():
        raise ValueError("Invalid reference embeddings")
    centroid = (center / norm).tolist()
    visual = {"encoder": identity, "embedding_mean": center.tolist(), "embedding_std": matrix.std(axis=0).tolist(),
              "centroid": centroid, "brightness": distributions([r["visual"]["brightness"] for r in records]),
              "contrast": distributions([r["visual"]["contrast"] for r in records]),
              "centroid_distance_in_sample": distributions([centroid_distance(r["embedding"], centroid) for r in records])}
    signals = [row["signals"] for row in records]
    confidence = [value for row in signals for value in row["confidence"]]
    prediction = {**attribution, "confidence_threshold": .25, "nms_iou": .7,
                  "confidence_histogram": np.histogram(confidence, bins=np.linspace(0, 1, 11))[0].tolist(),
                  "confidence_bin_edges": np.linspace(0, 1, 11).tolist(),
                  "defect_positive_rate": sum(s["present"] for s in signals) / len(signals),
                  "counts": distributions([s["count"] for s in signals]),
                  "class_counts": np.asarray([s["class_counts"] for s in signals]).sum(axis=0).tolist()}
    return {"manifest_sha256": manifest_sha, "partition": "development", "count": len(records),
            "samples": [entry["sample"] for entry in plan]}, visual, prediction


@celery.task(name="texdrift.replay")
def execute_replay(session_id, token, *, stop_at=None):
    with Session.begin() as db:
        claimed = db.execute(update(ReplaySession).where(
            ReplaySession.id == session_id, ReplaySession.token == token, ReplaySession.status == "queued"
        ).values(status="running")).rowcount
        if not claimed:
            return
        job = db.get(ReplaySession, session_id)
        if job.started_at is None:
            job.started_at = now()
        transition(job, "running")
        config, plan = job.config, job.plan
        reference = db.get(ReplayReference, job.reference_id) if job.reference_id else None

    try:
        if stop_at is not None and (config.get("protocol_id") != "p6_1-acquisition-followup-v1"
                                    or not job.position < stop_at < len(plan)
                                    or stop_at not in config["evaluation_frontiers"]):
            raise ValueError("Replay pause must use an approved predeclared acquisition frontier")
        end = len(plan) if stop_at is None else stop_at
        root, _, rows = development_manifest(config["manifest_sha256"])
        annotations = {row["id"]: row["boxes"] for row in rows}
        for index in range(job.position, end):
            with Session() as db:
                current = db.get(ReplaySession, session_id)
                if current.status != "running" or current.token != token:
                    return
            frame_start = time.perf_counter()
            values = frame_observation(root, plan[index], reference)
            with Session.begin() as db:
                current = db.get(ReplaySession, session_id, with_for_update=True)
                if current.status != "running" or current.token != token:
                    return
                seq = index + 1
                event = ReplayEvent(session_id=session_id, sequence=seq, processed_at=now(),
                                    release_sequence=seq + config["label_delay"], observation=values)
                db.add(event)
                current.position = seq
                persistence = time.perf_counter()
                db.flush()
                release_labels(db, session_id, seq, plan, annotations)
                db.flush()
                event.observation = {**values, "timing_ms": {**values["timing_ms"],
                    "persistence_flush": (time.perf_counter() - persistence) * 1000,
                    "processing_before_commit": (time.perf_counter() - frame_start) * 1000}}
                if seq == len(plan):
                    if config["reference_fit"]:
                        events = list(db.scalars(select(ReplayEvent).where(
                            ReplayEvent.session_id == session_id).order_by(ReplayEvent.sequence)))
                        provenance, visual, prediction = fit_reference(events, config["manifest_sha256"], plan)
                        db.add(ReplayReference(id=session_id, created_at=now(), provenance=provenance,
                                               visual=visual, prediction=prediction))
                    transition(current, "complete")
                elif seq == stop_at:
                    transition(current, "paused")
            if seq < end:
                time.sleep(max(0, 1 / config["fps"] - (time.perf_counter() - frame_start)))
    except Exception as exc:
        logger.exception("Replay failed session_id=%s", session_id)
        with Session.begin() as db:
            current = db.get(ReplaySession, session_id, with_for_update=True)
            if current.status == "running" and current.token == token:
                current.error = str(exc)[:500]
                transition(current, "failed")

