"""Adaptation preparation and owner-authorized research execution."""
import json
import os
import re
import shutil
from tempfile import TemporaryDirectory
from zipfile import BadZipFile
from pathlib import Path
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, ConfigDict
from sqlalchemy import select

from .adaptation_api import ANCHORS, CONFIG, adaptation_data, budgets, catalog, deployment, policy, settlements
from .adaptation_evidence import validate_released_support
from .adaptation_jobs_store import AdaptationJob, transition
from .adaptation_package import TRAIN_ACTIONS, group_order, package_inputs, select_training
from .adaptation_policy import estimate
from .adaptation_store import AdaptationApproval, AdaptationDecision
from .cpu_jobs import execute_cpu_adaptation, verified_reservation
from .db import ARTIFACT_ROOT, Session
from .drift_engine import digest, timestamp
from .model_api import run_checkpoint
from .model_store import MAX_RESULT_BYTES, MODEL_ROOT, TrainingRun
from .replay_store import now
from .research_jobs import ensure_parent, read_research_results, validate_research_result
from .training_data import DATASET_ID, FROZEN, frozen_rows, sha, training_subset

router = APIRouter(prefix="/api/v1/adaptation")
VALIDATION_PROTOCOL = Path(__file__).with_name("p6_validation_protocol.json")
RESEARCH_EXECUTION = Path(__file__).with_name("p6_research_execution.json")
RESEARCH_AUTHORIZATION = Path(__file__).with_name("p6_research_authorization.json")


def training_settings(workload, action):
    return {**workload, "optimizer": "AdamW" if action == "FINE_TUNE" else "auto",
                "lr0": .0003 if action == "FINE_TUNE" else .01,
                "mosaic": 0. if action == "FINE_TUNE" else 1.,
                "scale": .15 if action == "FINE_TUNE" else .5,
                "translate": .05 if action == "FINE_TUNE" else .1,
                "workers": 0, "deterministic": True, "amp": True, "close_mosaic": 0 if action == "FINE_TUNE" else 10}


def check_approval(decision, approval, active, current_policy, released):
    if not decision or not approval:
        raise ValueError("An approved recommendation is required")
    saved = decision.snapshot
    if saved["model"] != active:
        raise ValueError("Approved deployment generation or parent differs")
    action = saved["selected_action"]
    if action not in TRAIN_ACTIONS or saved["state"] != "recommended":
        raise ValueError("Approval is not for supported weight adaptation")
    pinned_policy = saved["policy"]
    if any(pinned_policy[key] != current_policy[key] for key in ("id", "version", "configuration_digest")):
        raise ValueError("Approved resource or policy configuration differs")
    cutoff = timestamp(saved["frontier_at"])
    if timestamp(approval.approved_at.isoformat()) < cutoff:
        raise ValueError("Approval precedes the decision frontier")
    pinned = saved["evidence"]["adaptation"]
    validate_released_support(pinned, cutoff)
    if released != pinned or pinned["dataset_id"] != DATASET_ID or not pinned["historical_ready"]:
        raise ValueError("Approved released sample provenance differs")
    if pinned["historical_manifests"] != {key: pair[1] for key, pair in FROZEN.items()}:
        raise ValueError("Approved historical manifest hashes differ")
    expected = estimate(action, CONFIG, released["images"], ANCHORS)
    option = saved["options"][action]
    if (not option["eligible"] or option["estimate"] != expected or expected["resources"] != approval.reservation
            or expected["resources"] is None or expected["workload"]["venue"] != "tesla_t4"):
        raise ValueError("Approved workload or resource reservation differs")
    return {"initiation_mode": "policy", "recommendation_id": decision.id, "session_id": decision.session_id,
            "decision_frontier": decision.frontier, "frontier_at": cutoff.isoformat(),
            "policy_id": pinned_policy["id"], "policy_version": pinned_policy["version"],
            "policy_configuration_sha256": pinned_policy["configuration_digest"],
            "parent": active, "action": action, "adaptation_manifest_sha256": pinned["manifest_sha256"],
            "historical_manifests": pinned["historical_manifests"], "released_samples": pinned["released_samples"],
            "training": training_settings(expected["workload"], action), "reservation": approval.reservation,
            "validation_protocol_sha256": sha(VALIDATION_PROTOCOL),
            "approved_at": timestamp(approval.approved_at.isoformat()).isoformat()}


def view(job):
    return {"id": job.id, "decision_id": job.decision_id, "state": job.state, "origin": job.origin,
            "research_reservation": job.research_reservation, "research_resource_receipt": job.research_resource_receipt,
            "created_at": timestamp(job.created_at.isoformat()).isoformat(), "contract": job.contract,
            "package": job.package, "error": job.error}


def package_path(job):
    return MODEL_ROOT / "adaptation" / job.id / "training.zip"


def execution_scope(job):
    scope = json.loads(RESEARCH_EXECUTION.read_bytes())
    if (not job or job.origin != "operator_research" or job.decision_id is not None
            or job.id != scope["job_id"] or digest(job.contract) != scope["contract_sha256"]
            or (job.package or {}).get("sha256") != scope["package_sha256"]
            or scope["resources"] != job.contract["proposed_reservation"]):
        raise HTTPException(409, "Job does not match the specific owner-approved execution scope.")
    return scope


@router.post("/jobs/{job_id}/authorize-execution")
def authorize_execution(job_id: UUID):
    with Session.begin() as db:
        active = deployment(db, locked=True)
        job = db.get(AdaptationJob, str(job_id))
        scope = execution_scope(job)
        if job.contract["parent"] != active:
            raise HTTPException(409, "Research parent deployment is stale.")
        path, parent = package_path(job), run_checkpoint(active["model_id"])
        if (not path.is_file() or sha(path) != scope["package_sha256"]
                or not parent.is_file() or sha(parent) != active["checkpoint_sha256"]
                or sha(VALIDATION_PROTOCOL) != job.contract["validation_protocol_sha256"]):
            raise HTTPException(409, "Research ZIP, parent or validation protocol failed integrity checks.")
        if job.research_reservation:
            if any(job.research_reservation.get(key) != value for key, value in scope.items()):
                raise HTTPException(409, "Existing reservation differs from owner authorization.")
            return job.research_reservation
        budget = budgets(db)
        if (job.state != "ready" or budget["caps"] != job.contract["resource_caps"]
                or any(value > budget["remaining"][key] for key, value in scope["resources"].items())
                or adaptation_data(db, timestamp(job.contract["frontier_at"]))["released_samples"]
                != job.contract["released_samples"]):
            raise HTTPException(409, "Research job, budget or released-label ledger differs.")
        job.research_reservation = {**scope, "approved_at": now().isoformat()}
        transition(job, "external_execution")
        return job.research_reservation


@router.get("/jobs/{job_id}/execution-receipt")
def execution_receipt(job_id: UUID):
    with Session() as db:
        job = db.get(AdaptationJob, str(job_id))
        scope = execution_scope(job)
        receipt = job.research_reservation or {}
        if (job.state != "external_execution" or job.contract["parent"] != deployment(db)
                or any(receipt.get(key) != value for key, value in scope.items())):
            raise HTTPException(409, "Research execution receipt is unavailable.")
        return JSONResponse(receipt, headers={"Content-Disposition": 'attachment; filename="execution-receipt.json"'})


@router.post("/jobs/{job_id}/research-result", status_code=202)
def research_result(job_id: UUID, file: UploadFile = File(...), sha256: str = Form(...),
                    trusted: bool = Form(False)):
    if not trusted or not re.fullmatch(r"[0-9a-fA-F]{64}", sha256):
        raise HTTPException(422, "Provide the result SHA-256 and confirm your trusted owner-controlled run.")
    sha256 = sha256.lower()
    key = str(job_id)
    directory = MODEL_ROOT / "jobs" / key
    try:
        with TemporaryDirectory(dir=MODEL_ROOT) as tmp:
            stage = Path(tmp)
            bundle = stage / "external.zip"
            size = 0
            with bundle.open("wb") as output:
                while block := file.file.read(1024 * 1024):
                    size += len(block)
                    if size > MAX_RESULT_BYTES:
                        raise HTTPException(413, "Research result ZIP exceeds the size limit.")
                    output.write(block)
            if sha(bundle) != sha256:
                raise ValueError("Result ZIP digest differs from the owner-provided value")
            with Session.begin() as db:
                active = deployment(db, locked=True)
                job = db.get(AdaptationJob, key)
                scope = execution_scope(job)
                receipt = job.research_reservation or {}
                if (job.contract["parent"] != active
                        or any(receipt.get(name) != value for name, value in scope.items())):
                    raise ValueError("Current deployment or separate execution reservation differs")
                ensure_parent(db, job)
                record = db.get(TrainingRun, key)
                if record:
                    if record.evidence["result_sha256"] != sha256:
                        raise ValueError("A different result already exists for this research job")
                else:
                    if job.state != "external_execution":
                        raise ValueError("Research execution was not authorized or job cannot accept results")
                    extract = stage / "result"
                    metadata = read_research_results(bundle, extract, job, digest(receipt))
                    directory.mkdir(parents=True, exist_ok=True)
                    accepted = directory / "upload.zip"
                    if accepted.exists() and sha(accepted) != sha256:
                        raise ValueError("Existing on-disk result differs")
                    if not (directory / "result").exists():
                        shutil.move(str(extract), str(directory / "result"))
                    elif any(sha(directory / "result" / name) != sha(extract / name)
                             for name in metadata["artifacts"].keys() | {"run.json"}):
                        raise ValueError("Existing on-disk artifacts differ")
                    bundle.replace(accepted)
                    db.add(TrainingRun(id=key, status="queued", origin="external_gpu",
                                       config=metadata["config"], evidence={
                                           "training": metadata, "result_sha256": sha256,
                                           "initiation_mode": "operator_research", "p8_policy_accounting": "exclude",
                                       }))
                    transition(job, "result_imported")
                state = job.state
    except (BadZipFile, KeyError, OSError, TypeError, ValueError) as exc:
        raise HTTPException(409, str(exc)) from exc
    if state == "result_imported":
        try:
            validate_research_result.apply_async(args=[key], retry=False)
        except Exception as exc:
            raise HTTPException(503, "Result saved. Resubmit the same ZIP to retry validation dispatch.") from exc
    return {"job_id": key, "run_id": key, "state": state}


def write_package(db, job, initializer, initializer_sha, cohorts=None):
    contract = job.contract
    try:
        root = ARTIFACT_ROOT / DATASET_ID
        if cohorts is None:
            original = frozen_rows(root)
            _, inventory = catalog(db)
            adaptation = [inventory[sample["id"]] for sample in contract["released_samples"]]
            cohorts = select_training(original["train"], adaptation, original["train_val"],
                                      contract["action"], contract["training"])
        path = package_path(job)
        path.parent.mkdir(parents=True, exist_ok=True)
        job.package = package_inputs(root, cohorts, initializer, initializer_sha, path,
                                     {"job_id": job.id, "contract_sha256": digest(contract), **contract})
        transition(job, "ready")
    except (KeyError, OSError, ValueError) as exc:
        transition(job, "failed")
        job.error = str(exc)[:500]


@router.post("/decisions/{decision_id}/prepare")
def prepare(decision_id: UUID):
    key = str(decision_id)
    with Session.begin() as db:
        active = deployment(db, locked=True)
        decision, approval = db.get(AdaptationDecision, key), db.get(AdaptationApproval, key)
        if not decision:
            raise HTTPException(404, "Adaptation decision not found.")
        if not approval:
            raise HTTPException(409, "An approved recommendation is required.")
        if key in settlements(db):
            raise HTTPException(409, "The resource reservation has already been settled.")
        budget = budgets(db)
        if any(budget["used"][k] + budget["reserved"][k] > cap for k, cap in budget["caps"].items()):
            raise HTTPException(409, "Reserved resources exceed current capacity.")
        try:
            released = adaptation_data(db, timestamp(decision.snapshot["frontier_at"]))
            contract = check_approval(decision, approval, active, policy(), released)
            parent_path = run_checkpoint(active["model_id"])
            if sha(parent_path) != active["checkpoint_sha256"]:
                raise ValueError("Approved parent checkpoint SHA-256 differs")
            parent = db.get(TrainingRun, active["model_id"])
            contract["parent_mlflow"] = parent.evidence["mlflow"]
            initial = parent_path
            initializer_sha = active["checkpoint_sha256"]
            if contract["action"] == "FULL_RETRAIN":
                initial = MODEL_ROOT / "cpu-smoke" / "initial" / "yolo11n.pt"
                initializer_sha = parent.evidence["training"]["pretrained_sha256"]
            contract["initializer_sha256"] = initializer_sha
        except (KeyError, OSError, ValueError) as exc:
            raise HTTPException(409, str(exc)) from exc
        job = db.scalar(select(AdaptationJob).where(AdaptationJob.decision_id == key))
        if job and job.contract != contract:
            raise HTTPException(409, "Pinned job contract differs from the approved inputs.")
        if job and job.state == "ready":
            path = package_path(job)
            if not path.is_file() or sha(path) != job.package["sha256"]:
                raise HTTPException(409, "Prepared package failed its integrity check.")
            return view(job)
        if job and job.state != "failed":
            raise HTTPException(409, "Job is beyond preparation.")
        if job:
            transition(job, "preparing")
            job.error = None
        else:
            job = AdaptationJob(id=str(uuid4()), decision_id=key, origin="policy", state="preparing",
                                created_at=now(), contract=contract)
            db.add(job)
        write_package(db, job, initial, initializer_sha)
        return view(job)


@router.get("/decisions/{decision_id}/job")
def job_detail(decision_id: UUID):
    with Session() as db:
        job = db.scalar(select(AdaptationJob).where(AdaptationJob.decision_id == str(decision_id)))
        return view(job) if job else None


@router.get("/jobs/{job_id}/package")
def download(job_id: UUID):
    with Session() as db:
        job = db.get(AdaptationJob, str(job_id))
        if not job:
            raise HTTPException(404, "Adaptation job not found.")
        state = "ready"
        if job.origin == "operator_research":
            scope = execution_scope(job)
            receipt = job.research_reservation or {}
            if any(receipt.get(key) != value for key, value in scope.items()):
                raise HTTPException(409, "Research package is held pending separate execution approval.")
            state = "external_execution"
        if job.state != state or job.contract["parent"] != deployment(db):
            raise HTTPException(409, "Current deployment is not eligible to download this package.")
        path = package_path(job)
        if not path.is_file() or sha(path) != job.package["sha256"]:
            raise HTTPException(409, "Prepared package failed its integrity check.")
        return FileResponse(path, filename=f"texdrift-adaptation-{job.id}.zip", media_type="application/zip")



class ResearchPreparation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    authorization_id: str


def research_job_id(scope):
    return str(uuid5(NAMESPACE_URL, "texdrift:" + scope["authorization_id"]))


def research_contract(scope, submitted_id, decision, active, released, cohorts, available):
    if submitted_id != scope["authorization_id"] or scope["authorized_by"] != "project_owner":
        raise ValueError("Explicit owner preparation authorization is required")
    if scope["execution_authorized"] is not False or active != scope["parent"]:
        raise ValueError("Research preparation requires the pinned active deployment and no execution approval")
    saved = decision.snapshot
    if (decision.id != scope["context_decision_id"] or decision.session_id != scope["session_id"]
            or decision.frontier != scope["frontier"] or saved["frontier_at"] != scope["cutoff"]
            or saved["model"] != active or saved["selected_action"] != "RETAIN_MODEL"):
        raise ValueError("Historical RETAIN_MODEL context differs")
    validate_released_support(released, timestamp(scope["cutoff"]))
    samples = released["released_samples"]
    if (released != saved["evidence"]["adaptation"] or len(samples) != 60
            or digest(samples) != scope["ledger_sha256"]
            or digest(sorted(sample["id"] for sample in samples)) != scope["roster_sha256"]
            or released["dataset_id"] != DATASET_ID
            or released["manifest_sha256"] != scope["adaptation_manifest_sha256"]
            or released["historical_manifests"] != {key: value[1] for key, value in FROZEN.items()}
            or not released["historical_ready"]):
        raise ValueError("Research release roster or ledger provenance differs")
    rehearsal = sorted(row["id"] for row in cohorts["train"] if row["partition"] == "train")
    validation = sorted(row["id"] for row in cohorts["val"])
    adaptation = sorted(row["id"] for row in cohorts["train"] if row["partition"] == "adaptation")
    if (len(rehearsal) != 60 or len(validation) != 374
            or adaptation != sorted(sample["id"] for sample in samples)
            or digest(rehearsal) != scope["rehearsal_sha256"]
            or digest(validation) != scope["internal_validation_ids_sha256"]):
        raise ValueError("Research training or validation manifest differs")
    workload = estimate("FINE_TUNE", CONFIG, len(samples), ANCHORS)
    settings = training_settings(workload["workload"], "FINE_TUNE")
    if (available["caps"] != scope["caps"] or workload["resources"] is None or settings["venue"] != "tesla_t4"
            or (settings["epochs"], settings["batch"], settings["imgsz"], settings["seed"]) != (20, 8, 640, 42)
            or sha(VALIDATION_PROTOCOL) != scope["validation_protocol_sha256"]):
        raise ValueError("Research configuration, budget caps or promotion protocol differs")
    proposed = scope["proposed_reservation"]
    if any(not workload["resources"][key] <= value <= available["remaining"][key] for key, value in proposed.items()):
        raise ValueError("Proposed research reservation exceeds remaining capacity")
    return {"initiation_mode": "operator_research", "recommendation_id": None,
            "context_decision_id": decision.id, "session_id": decision.session_id,
            "decision_frontier": decision.frontier, "frontier_at": scope["cutoff"], "parent": active,
            "action": "FINE_TUNE", "adaptation_manifest_sha256": released["manifest_sha256"],
            "historical_manifests": released["historical_manifests"], "released_samples": samples,
            "rehearsal_sample_ids": rehearsal, "internal_validation_ids_sha256": digest(validation),
            "training": settings, "estimate": workload["resources"], "reservation": None,
            "resource_caps": scope["caps"], "proposed_reservation": proposed, "authorization": scope,
            "execution_authorized": False, "validation_protocol_sha256": scope["validation_protocol_sha256"],
            "initializer_sha256": active["checkpoint_sha256"]}


@router.get("/research")
def research_detail():
    scope = json.loads(RESEARCH_AUTHORIZATION.read_bytes())
    with Session() as db:
        job = db.get(AdaptationJob, research_job_id(scope))
        result = db.get(TrainingRun, job.id) if job else None
        evidence = (result.evidence or {}) if result else {}
        return {"authorization": scope, "job": view(job) if job else None,
                "result": {"training": evidence.get("training"), "mlflow": evidence.get("mlflow"),
                           "validation": evidence.get("research_validation")} if result else None}


@router.post("/research/prepare")
def prepare_research(request: ResearchPreparation):
    scope = json.loads(RESEARCH_AUTHORIZATION.read_bytes())
    if request.authorization_id != scope["authorization_id"]:
        raise HTTPException(409, "Explicit owner preparation authorization is required.")
    with Session.begin() as db:
        active = deployment(db, locked=True)
        decision = db.get(AdaptationDecision, scope["context_decision_id"])
        if not decision:
            raise HTTPException(409, "Historical decision is unavailable.")
        try:
            released = adaptation_data(db, timestamp(scope["cutoff"]))
            root = ARTIFACT_ROOT / DATASET_ID
            original = frozen_rows(root)
            _, inventory = catalog(db)
            adaptation = [inventory[sample["id"]] for sample in released["released_samples"]]
            workload = estimate("FINE_TUNE", CONFIG, len(adaptation), ANCHORS)["workload"]
            cohorts = select_training(original["train"], adaptation, original["train_val"], "FINE_TUNE", workload)
            contract = research_contract(scope, request.authorization_id, decision, active, released, cohorts, budgets(db))
            parent_path = run_checkpoint(active["model_id"])
            if sha(parent_path) != active["checkpoint_sha256"]:
                raise ValueError("Pinned research checkpoint SHA-256 differs")
            parent = db.get(TrainingRun, active["model_id"])
            contract["parent_mlflow"] = parent.evidence["mlflow"]
        except (KeyError, OSError, ValueError) as exc:
            raise HTTPException(409, str(exc)) from exc
        job_id = research_job_id(scope)
        job = db.get(AdaptationJob, job_id)
        if job and (job.origin != "operator_research" or job.contract != contract):
            raise HTTPException(409, "Pinned research job contract differs.")
        if job and job.state == "ready":
            if not package_path(job).is_file() or sha(package_path(job)) != job.package["sha256"]:
                raise HTTPException(409, "Prepared research package failed its integrity check.")
            return view(job)
        if job and job.state != "failed":
            raise HTTPException(409, "Research job is beyond preparation.")
        if job:
            transition(job, "preparing")
            job.error = None
        else:
            job = AdaptationJob(id=job_id, origin="operator_research", state="preparing", created_at=now(), contract=contract)
            db.add(job)
        write_package(db, job, parent_path, active["checkpoint_sha256"], cohorts)
        return view(job)


CPU_RESEARCH_ID = str(uuid5(NAMESPACE_URL, "texdrift:p9-cpu-research-frame52-v1"))
CPU_RESERVATION = {"gpu_minutes": 0, "cpu_minutes": 6, "labels": 0}
CPU_WORKLOAD = {"images": 32, "historical_train_images": 16, "validation_images_proxy": 24,
                "venue": "local_cpu", "epochs": 1, "imgsz": 320, "batch": 4, "threads": 2,
                "seed": 42, "fit_timeout_s": 120}


class CpuExecutionApproval(BaseModel):
    model_config = ConfigDict(extra="forbid")
    authorization_id: str
    contract_sha256: str
    package_sha256: str


def cpu_view(db, job):
    if not job:
        return {"job": None, "workload": CPU_WORKLOAD, "reservation": CPU_RESERVATION}
    run = db.get(TrainingRun, job.id)
    evidence = (run.evidence or {}) if run else {}
    path = MODEL_ROOT / "adaptation" / job.id / "cpu/progress.json"
    progress = json.loads(path.read_bytes()) if path.is_file() else None
    return {"job": view(job), "contract_sha256": digest(job.contract), "progress": progress, "training": evidence.get("training"),
            "measured": evidence.get("cpu_measured"), "validation": evidence.get("research_validation"),
            "mlflow": evidence.get("mlflow"), "promotion_eligible": bool(run and run.status == "validated" and deployment(db) == job.contract["parent"])}


@router.get("/research/cpu")
def cpu_detail():
    with Session() as db:
        return cpu_view(db, db.get(AdaptationJob, CPU_RESEARCH_ID))


@router.post("/research/cpu/prepare")
def prepare_cpu():
    scope = json.loads(RESEARCH_AUTHORIZATION.read_bytes())
    with Session.begin() as db:
        active = deployment(db, locked=True)
        decision = db.get(AdaptationDecision, scope["context_decision_id"])
        if (active != scope["parent"] or not decision or decision.snapshot["selected_action"] != "RETAIN_MODEL"
                or sha(VALIDATION_PROTOCOL) != scope["validation_protocol_sha256"]):
            raise HTTPException(409, "Pinned research parent, P5 context or validation protocol differs.")
        released = adaptation_data(db, timestamp(scope["cutoff"]))
        if (digest(released["released_samples"]) != scope["ledger_sha256"]
                or released != decision.snapshot["evidence"]["adaptation"] or not released["historical_ready"]):
            raise HTTPException(409, "The previously released research roster differs.")
        job = db.get(AdaptationJob, CPU_RESEARCH_ID)
        if job:
            return cpu_view(db, job)
        root = ARTIFACT_ROOT / DATASET_ID
        original = frozen_rows(root)
        _, inventory = catalog(db)
        released_ids = {item["id"]: item for item in released["released_samples"]}
        chosen = list(group_order([inventory[key] for key in released_ids], CPU_WORKLOAD["seed"]))[:16]
        val = training_subset(original["train_val"], CPU_WORKLOAD["validation_images_proxy"], CPU_WORKLOAD["seed"])
        cohorts = select_training(original["train"], chosen, val, "FINE_TUNE", CPU_WORKLOAD)
        contract = {
            "initiation_mode": "operator_research", "recommendation_id": None, "decision_frontier": scope["frontier"],
            "context_decision_id": decision.id, "frontier_at": scope["cutoff"], "parent": active, "action": "FINE_TUNE",
            "released_samples": [released_ids[row["id"]] for row in cohorts["train"] if row["partition"] == "adaptation"],
            "adaptation_manifest_sha256": released["manifest_sha256"],
            "historical_manifests": released["historical_manifests"],
            "training": training_settings(CPU_WORKLOAD, "FINE_TUNE") | {"amp": False},
            "initializer_sha256": active["checkpoint_sha256"], "proposed_reservation": CPU_RESERVATION,
            "validation_protocol_sha256": scope["validation_protocol_sha256"],
            "execution_authorized": False, "p8_policy_accounting": "exclude",
        }
        job = AdaptationJob(id=CPU_RESEARCH_ID, origin="operator_research", state="preparing",
                            created_at=now(), contract=contract)
        db.add(job)
        write_package(db, job, run_checkpoint(active["model_id"]), active["checkpoint_sha256"], cohorts)
        return cpu_view(db, job)


@router.post("/research/cpu/execute", status_code=202)
def authorize_cpu(request: CpuExecutionApproval):
    authorized = os.getenv("TEXDRIFT_CPU_AUTHORIZATION")
    if not authorized or request.authorization_id != authorized:
        raise HTTPException(403, "Separate owner CPU execution approval is required.")
    with Session.begin() as db:
        active = deployment(db, locked=True)
        job = db.get(AdaptationJob, CPU_RESEARCH_ID)
        if (not job or not job.package or job.contract["parent"] != active
                or request.contract_sha256 != digest(job.contract)
                or request.package_sha256 != job.package["sha256"]):
            raise HTTPException(409, "CPU approval differs from the prepared contract or active deployment.")
        if job.research_reservation:
            receipt = verified_reservation(job)
            if receipt["execution_authorization_id"] != authorized:
                raise HTTPException(409, "CPU job was authorized by a different execution approval.")
        elif job.state == "ready":
            ledger = adaptation_data(db, timestamp(job.contract["frontier_at"]))
            by_id = {row["id"]: row for row in ledger["released_samples"]}
            remaining = budgets(db)["remaining"]
            path, parent_path = package_path(job), run_checkpoint(active["model_id"])
            if (any(by_id.get(row["id"]) != row for row in job.contract["released_samples"])
                    or not path.is_file() or sha(path) != request.package_sha256
                    or not parent_path.is_file() or sha(parent_path) != active["checkpoint_sha256"]
                    or sha(VALIDATION_PROTOCOL) != job.contract["validation_protocol_sha256"]
                    or any(value > remaining[key] for key, value in CPU_RESERVATION.items())):
                raise HTTPException(409, "CPU package, released labels, parent checkpoint or budget differs.")
            job.research_reservation = {"execution_authorization_id": authorized, "approved_at": now().isoformat(),
                                        "contract_sha256": request.contract_sha256,
                                        "package_sha256": request.package_sha256, "resources": CPU_RESERVATION}
            db.add(TrainingRun(id=job.id, status="queued", origin="local_cpu", config=job.contract["training"],
                               evidence={"initiation_mode": "operator_research", "p8_policy_accounting": "exclude"}))
            transition(job, "cpu_queued")
        else:
            raise HTTPException(409, "Prepare a verified CPU research package before authorizing execution.")
        state = job.state
    if state == "cpu_queued":
        try:
            execute_cpu_adaptation.apply_async(args=[CPU_RESEARCH_ID], retry=False)
        except Exception as exc:
            raise HTTPException(503, "CPU reservation saved. Retry the same approval to dispatch.") from exc
    return {"job_id": CPU_RESEARCH_ID, "state": state}
