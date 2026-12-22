"""Import an authorized owner run, account for actual resources and evaluate independently."""
import hashlib
import json
import logging
import math
import time
from pathlib import Path
from zipfile import ZipFile

from .adaptation_jobs_store import AdaptationJob, transition
from .adaptation_store import AdaptationDecision
from .db import EVALUATION_ROOT, Session
from .model_store import MAX_RESULT_BYTES, MODEL_ROOT, Deployment, TrainingRun, epoch_history, register_mlflow
from .research_validation import evaluate_promotion, promotion_rows
from .tasks import celery
from .training_data import DATASET_ID, NAMES, json_bytes, sha
from .yolo_pipeline import RESULT_FILES, load_detector, setup_runtime

logger = logging.getLogger(__name__)
PROTOCOL = Path(__file__).with_name("p6_validation_protocol.json")
RESOLVED_KEYS = ("epochs", "imgsz", "batch", "seed", "workers", "deterministic", "optimizer",
                 "lr0", "mosaic", "scale", "translate", "amp", "close_mosaic")


def metadata_for(job, raw, receipt_sha):
    contract, receipt = job.contract, job.research_reservation
    expected = {
        "architecture": "yolo11n", "classes": NAMES, "origin": "external_gpu",
        "job_id": job.id, "recommendation_id": None, "initiation_mode": "operator_research",
        "package_sha256": receipt["package_sha256"], "contract_sha256": receipt["contract_sha256"],
        "samples_sha256": job.package["samples_sha256"], "config": contract["training"],
        "parent": contract["parent"], "initializer_sha256": contract["initializer_sha256"],
        "action": contract["action"], "reservation": receipt["resources"],
        "execution_authorization_id": receipt["execution_authorization_id"],
        "execution_receipt_sha256": receipt_sha,
    }
    if any(raw.get(key) != value for key, value in expected.items()):
        raise ValueError("External result differs from the authorized receipt, workload or dataset package")
    runtime = raw["runtime"]
    versions = runtime["versions"]
    if ("T4" not in runtime["device"] or not versions["torch"].startswith("2.7.1+cu")
            or not versions["torchvision"].startswith("0.22.1+cu")
            or any(versions[k] != v for k, v in {
                "ultralytics": "8.3.161", "numpy": "2.2.6", "opencv-python": "4.11.0.86"}.items())):
        raise ValueError("External result did not use the approved T4 runtime and dependency pins")
    times = [raw[key] for key in ("duration_s", "internal_validation_duration_s", "gpu_workload_s")]
    if any(type(value) not in (int, float) or not math.isfinite(value) or value <= 0 for value in times):
        raise ValueError("Missing or invalid measured run durations")
    if times[2] < times[0] + times[1]:
        raise ValueError("GPU workload must include fit and standalone validation")
    return raw


def read_research_results(source, destination, job, receipt_sha):
    import yaml

    with ZipFile(source) as archive:
        items = archive.infolist()
        if (len(items) != len(RESULT_FILES) or set(archive.namelist()) != set(RESULT_FILES)
                or sum(item.file_size for item in items) > MAX_RESULT_BYTES
                or archive.getinfo("run.json").file_size > 64 * 1024):
            raise ValueError("Unexpected research result archive members or size")
        raw = metadata_for(job, json.loads(archive.read("run.json")), receipt_sha)
        if set(raw["artifacts"]) != set(RESULT_FILES) - {"run.json"}:
            raise ValueError("Result artifact digest roster differs")
        destination.mkdir()
        for name in RESULT_FILES:
            path = destination / name
            path.write_bytes(archive.read(name))
            if name != "run.json" and sha(path) != raw["artifacts"][name]:
                raise ValueError(f"Research artifact digest differs: {name}")
    args = yaml.safe_load((destination / "args.yaml").read_bytes())
    if any(args.get(key) != raw["config"][key] for key in RESOLVED_KEYS) or args.get("resume") is not False:
        raise ValueError("Resolved training arguments differ from the authorized configuration")
    history = epoch_history(destination)
    if [row["epoch"] for row in history] != list(range(1, raw["config"]["epochs"] + 1)):
        raise ValueError("External result does not record every authorized training epoch")
    return raw


def ensure_parent(db, job):
    parent = job.contract["parent"]
    active = db.get(Deployment, 1, with_for_update=True)
    context = db.get(AdaptationDecision, job.contract["context_decision_id"])
    if (not active or active.run_id != parent["model_id"] or active.generation != parent["deployment_generation"]
            or not context or context.snapshot["selected_action"] != "RETAIN_MODEL"):
        raise ValueError("Parent deployment or preserved P5 decision differs")
    return parent


@celery.task(name="texdrift.validate_research_result")
def validate_research_result(job_id):
    from .replay_store import now

    with Session.begin() as db:
        job = db.get(AdaptationJob, job_id, with_for_update=True)
        if not job or job.origin != "operator_research" or job.state != "result_imported":
            return
        run = db.get(TrainingRun, job_id)
        transition(job, "validating")
        run.status = "running"
        contract, reservation, evidence = job.contract, job.research_reservation, dict(run.evidence)
    metadata = evidence["training"]
    gpu = metadata["gpu_workload_s"] / 60
    start = time.perf_counter()
    duration = 0.0
    status, run_status, error = "failed", "failed", None
    try:
        if gpu > reservation["resources"]["gpu_minutes"]:
            status, run_status = "rejected", "rejected"
            error = "Measured T4 workload exceeds the approved reservation."
            with Session.begin() as db:
                transition(db.get(AdaptationJob, job_id, with_for_update=True), "rejected")
                finish(db, job_id, run_status, error, evidence, gpu, 0.0, now())
            return
        with Session.begin() as db:
            parent = ensure_parent(db, db.get(AdaptationJob, job_id))
        passed, duration, report = validate_candidate(
            job_id, parent, contract, metadata, evidence, start, start + reservation["resources"]["cpu_minutes"] * 60)
        status, run_status = ("completed", "validated") if passed else ("rejected", "rejected")
        if not passed:
            error = "Independent validation gates failed: " + ", ".join(k for k, ok in report["gates"].items() if not ok)
    except Exception as exc:
        duration = duration or time.perf_counter() - start
        logger.exception("Research result validation failed job_id=%s", job_id)
        error = str(exc)[:500]
    with Session.begin() as db:
        job = db.get(AdaptationJob, job_id, with_for_update=True)
        transition(job, status)
        finish(db, job_id, run_status, error, evidence, gpu, duration / 60, now())


def finish(db, job_id, state, error, evidence, gpu, cpu, completed_at):
    job, run = db.get(AdaptationJob, job_id), db.get(TrainingRun, job_id)
    job.error = run.error = error
    receipt = {"completed_at": completed_at.isoformat(), "actual_resources": {
        "gpu_minutes": gpu, "cpu_minutes": cpu, "labels": 0,
    }, "execution_authorization_id": job.research_reservation["execution_authorization_id"],
        "result_sha256": evidence.get("result_sha256"), "p8_policy_accounting": "exclude"}
    job.research_resource_receipt = receipt
    run.status, run.evidence = state, {**evidence, "research_resource_receipt": receipt}


def validate_candidate(job_id, parent, contract, metadata, evidence, start, deadline):
    directory = MODEL_ROOT / "jobs" / job_id / "result"
    if sha(PROTOCOL) != contract["validation_protocol_sha256"]:
        raise ValueError("Frozen evaluation protocol checksum differs")
    protocol = json.loads(PROTOCOL.read_bytes())
    parent_path = MODEL_ROOT / "jobs" / parent["model_id"] / "result/best.pt"
    candidate_path = directory / "best.pt"
    if sha(parent_path) != parent["checkpoint_sha256"] or any(
        sha(directory / name) != expected for name, expected in metadata["artifacts"].items()
    ):
        raise ValueError("Registered parent or imported artifacts changed")
    protocol_rows = promotion_rows(EVALUATION_ROOT / DATASET_ID, protocol)
    with ZipFile(MODEL_ROOT / "adaptation" / job_id / "training.zip") as archive:
        sample_bytes = archive.read("samples.json")
    if hashlib.sha256(sample_bytes).hexdigest() != metadata["samples_sha256"]:
        raise ValueError("Training sample manifest digest differs")
    samples = json.loads(sample_bytes)
    for key in ("id", "group", "decoded_sha256", "file_sha256"):
        used = {row[key] for rows in samples.values() for row in rows}
        if used & {row[key] for row in protocol_rows}:
            raise ValueError(f"Promotion overlap with training or checkpoint-selection data: {key}")
    runtime = setup_runtime("cpu", protocol["cpu"]["threads"])
    load_detector(directory / "last.pt")
    models = {"incumbent": load_detector(parent_path), "candidate": load_detector(candidate_path)}
    report = evaluate_promotion(models, EVALUATION_ROOT / DATASET_ID, protocol, deadline)
    duration = time.perf_counter() - start
    report.update({"protocol_sha256": contract["validation_protocol_sha256"], "runtime": runtime,
                   "gpu_workload_s": metadata.get("gpu_workload_s", 0), "cpu_validation_s": duration})
    report["gates"]["cpu_validation_reservation"] = time.perf_counter() <= deadline
    verification = directory / "local-evaluation"
    verification.mkdir(exist_ok=True)
    (verification / "metrics.json").write_bytes(json_bytes(report))
    evidence["research_validation"] = report
    evidence["checkpoint_sha256"] = sha(candidate_path)
    passed = all(report["gates"].values())
    if "clean" in report:
        metrics = report["clean"]["candidate"]
        evidence["validation"] = {**metrics, "images": report["images"],
                                  "false_positive_boxes_on_negatives": metrics["negative_false_positive_boxes"],
                                  "configuration": {
                                      "negative_operating_confidence": protocol["cpu"]["operating_confidence"],
                                  }}
        evidence["mlflow"] = register_mlflow(
            job_id, directory, metadata, metrics, evidence["checkpoint_sha256"],
            research_contract={**contract, "execution_authorized": True, "job_id": job_id},
            validation_passed=passed,
        )
    return passed, duration, report
