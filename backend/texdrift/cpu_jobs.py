"""Celery claim and actual-cost settlement for explicitly approved CPU training."""
import json
import logging
import subprocess
import sys
import time

from .adaptation_jobs_store import AdaptationJob, transition
from .db import Session
from .drift_engine import digest
from .model_store import MODEL_ROOT, TrainingRun
from .replay_store import now
from .research_jobs import ensure_parent, finish, validate_candidate
from .tasks import celery
from .training_data import json_bytes, sha

logger = logging.getLogger(__name__)


def verified_reservation(job):
    receipt = job.research_reservation or {}
    if (job.origin != "operator_research" or job.decision_id is not None
            or job.contract["training"]["venue"] != "local_cpu"
            or not receipt.get("execution_authorization_id") or not receipt.get("approved_at")
            or receipt.get("contract_sha256") != digest(job.contract)
            or receipt.get("package_sha256") != (job.package or {}).get("sha256")
            or receipt.get("resources") != job.contract["proposed_reservation"]):
        raise ValueError("CPU job lacks the exact owner execution reservation")
    return receipt


def fit_cpu(job_id, package, package_sha, deadline):
    work = MODEL_ROOT / "adaptation" / job_id / "cpu"
    output = MODEL_ROOT / "jobs" / job_id / "result"
    work.mkdir(parents=True, exist_ok=False)
    output.mkdir(parents=True, exist_ok=False)
    remaining = deadline - time.perf_counter()
    if remaining <= 0:
        raise TimeoutError("CPU fit deadline elapsed")
    with (output / "training.log").open("wb") as log:
        subprocess.run([sys.executable, "-m", "texdrift.cpu_training", str(package), package_sha,
                        str(work), str(output)], stdout=log, stderr=subprocess.STDOUT,
                       check=True, timeout=remaining)
    run_file = output / "run.json"
    metadata = json.loads(run_file.read_bytes())
    metadata["artifacts"]["training.log"] = sha(output / "training.log")
    temporary = run_file.with_suffix(".partial")
    temporary.write_bytes(json_bytes(metadata))
    temporary.replace(run_file)
    return output, metadata


@celery.task(name="texdrift.execute_cpu_adaptation", soft_time_limit=375, time_limit=420)
def execute_cpu_adaptation(job_id):
    with Session.begin() as db:
        job = db.get(AdaptationJob, job_id, with_for_update=True)
        if not job or job.state != "cpu_queued":
            return
        reservation = verified_reservation(job)
        run = db.get(TrainingRun, job_id)
        transition(job, "cpu_running")
        run.status = "running"
        contract, package, evidence = job.contract, dict(job.package), dict(run.evidence)
    start = time.perf_counter()
    status, run_status, error = "failed", "failed", None
    fit_seconds, validation_seconds = None, None
    try:
        with Session.begin() as db:
            parent = ensure_parent(db, db.get(AdaptationJob, job_id))
        package_path = MODEL_ROOT / "adaptation" / job_id / "training.zip"
        if sha(package_path) != package["sha256"]:
            raise ValueError("CPU training package failed integrity verification")
        parent_checkpoint = MODEL_ROOT / "jobs" / parent["model_id"] / "result/best.pt"
        if sha(parent_checkpoint) != parent["checkpoint_sha256"]:
            raise ValueError("Active parent checkpoint failed integrity verification")
        deadline = start + reservation["resources"]["cpu_minutes"] * 60
        output, metadata = fit_cpu(job_id, package_path, package["sha256"],
                                   min(deadline, start + contract["training"]["fit_timeout_s"]))
        fit_seconds = time.perf_counter() - start
        if (metadata["job_id"] != job_id or metadata["origin"] != "local_cpu"
                or metadata["parent"] != parent or metadata["config"] != contract["training"]
                or metadata["samples_sha256"] != package["samples_sha256"]
                or metadata["contract_sha256"] != reservation["contract_sha256"]
                or metadata["package_sha256"] != reservation["package_sha256"]):
            raise ValueError("CPU result identity differs from approved job")
        evidence.update(training=metadata, result_sha256=sha(output / "run.json"))
        with Session.begin() as db:
            job = db.get(AdaptationJob, job_id, with_for_update=True)
            ensure_parent(db, job)
            transition(job, "validating")
            db.get(TrainingRun, job_id).evidence = dict(evidence)
        passed, validation_seconds, report = validate_candidate(job_id, parent, contract, metadata, evidence,
                                               time.perf_counter(), deadline)
        status, run_status = ("completed", "validated") if passed else ("rejected", "rejected")
        if not passed:
            error = "Independent validation gates failed: " + ", ".join(k for k, ok in report["gates"].items() if not ok)
    except subprocess.TimeoutExpired:
        error = "CPU training exceeded its authorized fit deadline."
    except Exception as exc:
        logger.exception("CPU job failed job_id=%s", job_id)
        error = str(exc)[:500]
    elapsed = time.perf_counter() - start
    compute = fit_seconds + validation_seconds if validation_seconds is not None else elapsed
    evidence["cpu_measured"] = {"fit_workflow_s": fit_seconds, "validation_s": validation_seconds,
                                "compute_s": compute, "worker_elapsed_s": elapsed}
    with Session.begin() as db:
        job = db.get(AdaptationJob, job_id, with_for_update=True)
        if status == "completed":
            try:
                ensure_parent(db, job)
            except ValueError as exc:
                status, run_status, error = "rejected", "rejected", str(exc)
        transition(job, status)
        finish(db, job_id, run_status, error, evidence, 0, compute / 60, now())
