import subprocess

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from texdrift import cpu_jobs
from texdrift.adaptation_jobs_store import AdaptationJob
from texdrift.api import app
from texdrift.db import Base
from texdrift.drift_engine import digest
from texdrift.model_store import TrainingRun
from texdrift.replay_store import now
from texdrift.training_data import json_bytes, sha


def test_cpu_execution_disabled_without_owner_approval(monkeypatch):
    monkeypatch.delenv("TEXDRIFT_CPU_AUTHORIZATION", raising=False)
    assert TestClient(app).post("/api/v1/adaptation/research/cpu/execute", json={
        "authorization_id": "not-approved", "contract_sha256": "fixture", "package_sha256": "fixture",
    }).status_code == 403


@pytest.mark.parametrize("outcome", ["accepted", "rejected", "timeout", "stale"])
def test_cpu_worker_claim_and_measured_settlement(tmp_path, monkeypatch, outcome):
    factory = sessionmaker(create_engine(f"sqlite:///{tmp_path / 'cpu.db'}"), expire_on_commit=False)
    Base.metadata.create_all(factory.kw["bind"])
    monkeypatch.setattr(cpu_jobs, "Session", factory)
    monkeypatch.setattr(cpu_jobs, "MODEL_ROOT", tmp_path)
    job_id = "fixture-cpu"
    parent = {"model_id": "v1", "deployment_generation": 1, "model_version": "1"}
    parent_path = tmp_path / "jobs/v1/result/best.pt"
    parent_path.parent.mkdir(parents=True)
    parent_path.write_bytes(b"checkpoint fixture")
    parent["checkpoint_sha256"] = sha(parent_path)
    bundle = tmp_path / "adaptation" / job_id / "training.zip"
    bundle.parent.mkdir(parents=True)
    bundle.write_bytes(b"package fixture")
    resources = {"gpu_minutes": 0, "cpu_minutes": 6, "labels": 0}
    plan = {"venue": "local_cpu", "fit_timeout_s": 120}
    contract = {"parent": parent, "training": plan, "proposed_reservation": resources}
    receipt = {"execution_authorization_id": "owner-fixture", "approved_at": now().isoformat(),
               "contract_sha256": digest(contract), "package_sha256": sha(bundle), "resources": resources}
    package = {"sha256": sha(bundle), "samples_sha256": "sample-fixture"}
    with factory.begin() as db:
        db.add(AdaptationJob(id=job_id, state="cpu_queued", origin="operator_research", contract=contract,
                              package=package, research_reservation=receipt, created_at=now()))
        db.add(TrainingRun(id=job_id, status="queued", origin="local_cpu", config=plan, evidence={}))

    calls = []

    def ensure(db, job):
        if outcome == "stale":
            raise ValueError("stale deployment")
        return parent

    def fit(*args):
        calls.append("fit")
        if outcome == "timeout":
            raise subprocess.TimeoutExpired("fixture", 120)
        output = tmp_path / "fixture-result"
        output.mkdir()
        metadata = {"job_id": job_id, "origin": "local_cpu", "parent": parent, "config": plan,
                    "samples_sha256": package["samples_sha256"], "package_sha256": package["sha256"],
                    "contract_sha256": receipt["contract_sha256"]}
        (output / "run.json").write_bytes(json_bytes(metadata))
        return output, metadata

    def validate(job_id, parent, contract, metadata, evidence, start, deadline):
        calls.append("validate")
        passed = outcome == "accepted"
        report = {"gates": {"fixture_gate": passed}}
        evidence.update(research_validation=report, mlflow={"run_id": "fixture-registration"})
        return passed, 0.0, report

    monkeypatch.setattr(cpu_jobs, "ensure_parent", ensure)
    monkeypatch.setattr(cpu_jobs, "fit_cpu", fit)
    monkeypatch.setattr(cpu_jobs, "validate_candidate", validate)
    cpu_jobs.execute_cpu_adaptation.run(job_id)
    cpu_jobs.execute_cpu_adaptation.run(job_id)
    expected = {"accepted": "completed", "rejected": "rejected", "timeout": "failed", "stale": "failed"}[outcome]
    with factory() as db:
        job = db.get(AdaptationJob, job_id)
        assert job.state == expected
        receipt = job.research_resource_receipt["actual_resources"]
        assert receipt["cpu_minutes"] >= 0 and receipt["gpu_minutes"] == receipt["labels"] == 0
        if outcome in {"accepted", "rejected"}:
            assert db.get(TrainingRun, job_id).evidence["mlflow"]["run_id"] == "fixture-registration"
            assert calls == ["fit", "validate"]
        else:
            assert calls == ([] if outcome == "stale" else ["fit"])
            assert ("stale" if outcome == "stale" else "deadline") in job.error
