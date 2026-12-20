import json
import logging

from sqlalchemy import update

from .db import ARTIFACT_ROOT, Session
from .model_store import MODEL_ROOT, TrainingRun, read_results, register_mlflow
from .tasks import celery
from .training_data import DATASET_ID, export_bundle, sha, unpack_bundle
from .yolo_pipeline import evaluate, setup_runtime, train

logger = logging.getLogger(__name__)


@celery.task(name="texdrift.train_or_import")
def train_or_import(run_id):
    with Session.begin() as session:
        claimed = session.execute(
            update(TrainingRun).where(TrainingRun.id == run_id, TrainingRun.status == "queued")
            .values(status="running")
        ).rowcount
        if not claimed:
            return
        run = session.get(TrainingRun, run_id)
    directory = MODEL_ROOT / "jobs" / run_id
    try:
        directory.mkdir(parents=True, exist_ok=True)
        artifacts = directory / "result"
        bundle = MODEL_ROOT / "fabrid-v5-training.zip"
        if not bundle.is_file():
            export_bundle(ARTIFACT_ROOT / DATASET_ID, bundle)
        if run.origin == "external_gpu":
            metadata = read_results(directory / "upload.zip", artifacts)
            if metadata["training_bundle_sha256"] != sha(bundle):
                raise ValueError("Externally reported bundle SHA-256 differs from approved bundle")
        else:
            train(bundle, artifacts, {**run.config, "device": "cpu", "seed": 42, "threads": 2})
            metadata = json.loads((artifacts / "run.json").read_bytes())
        checkpoint = artifacts / "best.pt"
        checksum = sha(checkpoint)
        if checksum != metadata["artifacts"]["best.pt"]:
            raise ValueError("Checkpoint integrity check failed")
        full = directory / "local-data"
        unpack_bundle(bundle, full)
        environment = setup_runtime("cpu", 2)
        metrics = evaluate(checkpoint, full, artifacts / "local-evaluation",
                           device="cpu", imgsz=metadata["config"]["imgsz"], batch=4)
        version = None if metadata["config"]["smoke"] else register_mlflow(
            run_id, artifacts, metadata, metrics, checksum
        )
        with Session.begin() as session:
            record = session.get(TrainingRun, run_id)
            record.status = "smoke_verified" if version is None else "validated"
            record.evidence = {"checkpoint_sha256": checksum, "training": metadata,
                               "validation": metrics, "validation_runtime": environment, "mlflow": version}
    except Exception as exc:
        logger.exception("P2 job failed run_id=%s", run_id)
        with Session.begin() as session:
            record = session.get(TrainingRun, run_id)
            record.status = "failed"
            record.error = str(exc)[:500]

