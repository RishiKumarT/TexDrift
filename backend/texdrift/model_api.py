import io
import logging
import os
import re
import threading
import time
from functools import lru_cache
from pathlib import Path
from uuid import UUID, uuid4

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image, ImageOps
from pydantic import BaseModel, Field
from sqlalchemy import select

from .db import ARTIFACT_ROOT, Session
from .model_jobs import train_or_import
from .model_store import MAX_RESULT_BYTES, MODEL_ROOT, Deployment, TrainingRun, epoch_history
from .training_data import DATASET_ID, NAMES, sha
from .yolo_pipeline import load_detector, setup_runtime

router = APIRouter(prefix="/api/v1")
logger = logging.getLogger(__name__)
inference_lock = threading.Lock()
MAX_IMAGE_BYTES = 12 * 1024 * 1024
INSPECTION_SIZE = int(os.getenv("YOLO_INFERENCE_SIZE", "640"))


class CpuConfig(BaseModel):
    epochs: int = Field(default=1, ge=1, le=60)
    batch: int = Field(default=4, ge=1, le=16)
    imgsz: int = Field(default=320)
    smoke: bool = True


def enqueue(run_id, origin, config):
    run = TrainingRun(id=run_id, origin=origin, config=config, status="queued")
    with Session.begin() as session:
        session.add(run)
    try:
        train_or_import.apply_async(args=[run_id], retry=False)
    except Exception as exc:
        logger.exception("Training dispatch failed run_id=%s", run_id)
        with Session.begin() as session:
            record = session.get(TrainingRun, run_id)
            if record.status == "queued":
                record.status, record.error = "failed", "Could not dispatch training job"
        raise HTTPException(503, "Training broker unavailable") from exc
    return {"id": run_id, "status": "queued"}


@router.get("/training/bundle")
def training_bundle():
    bundle = MODEL_ROOT / "fabrid-v5-training.zip"
    if not bundle.is_file():
        raise HTTPException(503, "Prepare the frozen training bundle using scripts/export_p2_bundle.py")
    return FileResponse(bundle, filename=bundle.name)


@router.post("/training/cpu", status_code=202)
def start_cpu(config: CpuConfig):
    if config.imgsz not in (320, 640):
        raise HTTPException(422, "Use image size 320 or 640")
    return enqueue(str(uuid4()), "local_cpu", config.model_dump())


@router.post("/training/import", status_code=202)
def import_external(file: UploadFile = File(...), trusted: bool = Form(False)):
    if not trusted:
        raise HTTPException(422, "Confirm that the ZIP came from your trusted owner-controlled run")
    run_id = str(uuid4())
    directory = MODEL_ROOT / "jobs" / run_id
    directory.mkdir(parents=True)
    temporary = directory / "upload.partial"
    size = 0
    try:
        with temporary.open("wb") as output:
            while block := file.file.read(1024 * 1024):
                size += len(block)
                if size > MAX_RESULT_BYTES:
                    raise HTTPException(413, "Result ZIP is too large")
                output.write(block)
        if size == 0:
            raise HTTPException(422, "Result ZIP is empty")
        temporary.replace(directory / "upload.zip")
    finally:
        temporary.unlink(missing_ok=True)
    return enqueue(run_id, "external_gpu", {})


def describe(run):
    result = MODEL_ROOT / "jobs" / run.id / "result"
    return {
        "id": run.id, "status": run.status, "origin": run.origin, "error": run.error,
        "config": run.config, "evidence": run.evidence, "history": epoch_history(result),
    }


@router.get("/training")
def training_runs():
    with Session() as session:
        return [describe(run) for run in session.scalars(select(TrainingRun))]


@router.get("/models")
def models():
    with Session() as session:
        deployment = session.get(Deployment, 1)
        runs = session.scalars(select(TrainingRun).where(TrainingRun.status == "validated"))
        return {"active_id": deployment.run_id, "generation": deployment.generation,
                "models": [describe(run) for run in runs]}


@router.get("/models/{run_id}/confusion-matrix")
def confusion_matrix(run_id: UUID):
    with Session() as session:
        run = session.get(TrainingRun, str(run_id))
        if not run or not run.evidence:
            raise HTTPException(404, "Verified evaluation unavailable")
    path = MODEL_ROOT / "jobs" / str(run_id) / "result/local-evaluation/validation/confusion_matrix.png"
    if not path.is_file():
        raise HTTPException(404, "Confusion matrix unavailable")
    return FileResponse(path, media_type="image/png")


def run_checkpoint(run_id):
    return MODEL_ROOT / "jobs" / run_id / "result/best.pt"


@lru_cache(maxsize=1)
def cached_detector(run_id, checksum):
    checkpoint = run_checkpoint(run_id)
    if sha(checkpoint) != checksum:
        raise ValueError("Checkpoint checksum differs")
    setup_runtime("cpu", 2)
    return load_detector(checkpoint)


@router.post("/models/{run_id}/activate")
def activate(run_id: UUID):
    key = str(run_id)
    with Session.begin() as session:
        record = session.get(TrainingRun, key)
        if not record or record.status != "validated" or not record.evidence.get("mlflow"):
            raise HTTPException(409, "A registered, locally validated full run is required")
        with inference_lock:
            try:
                cached_detector(key, record.evidence["checkpoint_sha256"])
            except Exception as exc:
                logger.exception("Checkpoint load failed run_id=%s", key)
                raise HTTPException(503, "Validated checkpoint could not be loaded") from exc
        deployment = session.scalar(select(Deployment).where(Deployment.id == 1).with_for_update())
        if deployment.run_id and deployment.run_id != key:
            raise HTTPException(409, "Replacing the active baseline belongs to the later model lifecycle phase")
        if deployment.run_id != key:
            deployment.run_id = key
            deployment.generation += 1
        return {"active_id": key, "generation": deployment.generation}


def decode_image(raw):
    if len(raw) > MAX_IMAGE_BYTES:
        raise HTTPException(413, "Image exceeds 12 MiB")
    try:
        with Image.open(io.BytesIO(raw)) as image:
            if image.format not in {"JPEG", "PNG", "WEBP"} or image.width * image.height > 25_000_000:
                raise ValueError("unsupported dimensions or format")
            if getattr(image, "is_animated", False):
                raise ValueError("animated images require a video workflow")
            return ImageOps.exif_transpose(image).convert("RGB")
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise HTTPException(422, "Expected a valid JPEG, PNG or WebP image under 25 megapixels") from exc


def inspect_image(raw):
    started = time.perf_counter()
    return inspect_pixels(decode_image(raw), started)


def inspect_pixels(image, started=None):
    started = time.perf_counter() if started is None else started
    with Session() as session:
        deployment = session.get(Deployment, 1)
        if not deployment or not deployment.run_id:
            raise HTTPException(409, "No active baseline model")
        run = session.get(TrainingRun, deployment.run_id)
    with inference_lock:
        try:
            model = cached_detector(run.id, run.evidence["checkpoint_sha256"])
            inference_start = time.perf_counter()
            result = model.predict(image, device="cpu", imgsz=INSPECTION_SIZE, conf=.25, iou=.7, verbose=False)[0]
            inference_ms = (time.perf_counter() - inference_start) * 1000
        except Exception as exc:
            logger.exception("CPU inference failed run_id=%s", run.id)
            raise HTTPException(503, "Active detector could not complete inference") from exc
    predictions = [
        {"xyxy": xyxy, "class_id": int(category), "class_name": NAMES[int(category)], "confidence": confidence}
        for xyxy, category, confidence in zip(result.boxes.xyxy.tolist(), result.boxes.cls.tolist(),
                                               result.boxes.conf.tolist())
    ]
    return {
        "model_id": run.id, "model_version": run.evidence["mlflow"]["version"],
        "deployment_generation": deployment.generation, "width": image.width, "height": image.height,
        "predictions": predictions, "inference_ms": inference_ms,
        "request_ms": (time.perf_counter() - started) * 1000, "imgsz": INSPECTION_SIZE,
    }


@router.post("/inspection/image")
def upload_image(file: UploadFile = File(...)):
    return inspect_image(file.file.read(MAX_IMAGE_BYTES + 1))


@router.post("/inspection/dataset/{partition}/{sample_id}")
def dataset_image(partition: str, sample_id: str):
    if partition not in {"train", "train_val", "development"} or not re.fullmatch(r"[a-f0-9]{24}", sample_id):
        raise HTTPException(404, "Dataset sample unavailable for inspection")
    paths = list((ARTIFACT_ROOT / DATASET_ID / "images" / partition).glob(f"{sample_id}.*"))
    if len(paths) != 1:
        raise HTTPException(404, "Dataset sample unavailable for inspection")
    with Path(paths[0]).open("rb") as stream:
        return inspect_image(stream.read(MAX_IMAGE_BYTES + 1))

