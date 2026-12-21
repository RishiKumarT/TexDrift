from copy import deepcopy
from datetime import datetime, timezone
import json
from types import SimpleNamespace
from zipfile import ZipFile

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from texdrift import adaptation_api as policy_api
from texdrift import adaptation_jobs_api as api
from texdrift.adaptation_jobs_store import AdaptationJob, transition
from texdrift.adaptation_package import adaptation_annotations, package_inputs, select_training
from texdrift.adaptation_policy import estimate
from texdrift.adaptation_store import AdaptationApproval, AdaptationDecision
from texdrift.adaptation_verification import synthetic_evidence
from texdrift.api import app
from texdrift.db import Base
from texdrift.model_store import TrainingRun, mlflow_attribution
from texdrift.replay_store import ReplaySession
from texdrift.training_data import DATASET_ID, FROZEN, json_bytes, label_text, sha

STAMP = datetime(2000, 1, 2, tzinfo=timezone.utc)
KEY = "74a52cbf-0918-4112-8b75-1819cac7f283"


def build_corpus(tmp_path, counts=(5, 5, 5)):
    splits = {}
    for index, partition in enumerate(("train", "adaptation", "train_val")):
        rows = splits[partition] = []
        for i in range(counts[index]):
            number = sum(counts[:index]) + i
            sample = f"{number:024x}"
            image = tmp_path / f"images/{partition}/{sample}.jpg"
            label = tmp_path / f"labels/{partition}/{sample}.txt"
            for path in (image, label):
                path.parent.mkdir(parents=True, exist_ok=True)
            image.write_bytes(sample.encode())
            row = {"id": sample, "image": image.relative_to(tmp_path).as_posix(), "partition": partition,
                   "group": f"test-group-{number}", "file_sha256": sha(image), "decoded_sha256": f"{number:064x}",
                   "width": 10, "height": 10, "boxes": [[i % 5, 1, 1, 5, 5]] if i % 5 < 4 else []}
            if partition != "adaptation":
                label.write_text(label_text(row))
            rows.append(row)
    return splits


@pytest.fixture
def corpus(tmp_path):
    return build_corpus(tmp_path)


def adaptation_provenance(root, rows):
    manifest = root / "adaptation.json"
    manifest.write_bytes(json_bytes(rows))
    return {"job_id": KEY, "adaptation_manifest_sha256": sha(manifest),
            "released_samples": [{k: row[k] for k in ("id", "group", "file_sha256")} | {
                "released_at": STAMP.isoformat(), "class_boxes": [sum(b[0] == c for b in row["boxes"]) for c in range(4)]
            } for row in rows]}


def test_deterministic_package_and_protected_isolation(tmp_path, corpus):
    workload = {"seed": 42, "images": 10, "historical_train_images": 5}
    inputs = select_training(corpus["train"], corpus["adaptation"], corpus["train_val"], "FINE_TUNE", workload)
    parent = tmp_path / "initializer.pt"
    parent.write_bytes(b"test checkpoint placeholder")
    first, second = tmp_path / "first.zip", tmp_path / "second.zip"
    provenance = adaptation_provenance(tmp_path, corpus["adaptation"])
    package_inputs(tmp_path, inputs, parent, sha(parent), first, provenance)
    package_inputs(tmp_path, inputs, parent, sha(parent), second, provenance)
    assert sha(first) == sha(second)
    with ZipFile(first) as archive:
        manifest = json.loads(archive.read("samples.json"))
        assert {row["partition"] for row in manifest["train"]} == {"train", "adaptation"}
        assert {row["partition"] for row in manifest["val"]} == {"train_val"}
        assert len({row["group"] for row in manifest["train"]}) == 10
        assert json.loads(archive.read("job.json"))["coverage"]["train"]["negative_images"] == 2
        assert archive.read(f"labels/train/{corpus['adaptation'][-1]['id']}.txt") == b""
        assert archive.read(f"labels/train/{corpus['adaptation'][0]['id']}.txt") == label_text(corpus["adaptation"][0]).encode()
    with pytest.raises(ValueError, match="released ledger"):
        package_inputs(tmp_path, inputs, parent, sha(parent), second,
                       {**provenance, "released_samples": provenance["released_samples"][1:]})
    with pytest.raises(ValueError, match="unauthorized partition"):
        package_inputs(tmp_path, {**inputs, "val": [{**inputs["val"][0], "partition": "promotion"}]},
                       parent, sha(parent), second, provenance)
    label = tmp_path / f"labels/train/{corpus['train'][0]['id']}.txt"
    label.write_text("incorrect")
    with pytest.raises(ValueError, match="YOLO label differs"):
        package_inputs(tmp_path, inputs, parent, sha(parent), second, provenance)
    with pytest.raises(ValueError, match="checkpoint SHA-256"):
        package_inputs(tmp_path, inputs, parent, "0" * 64, second, provenance)
    bad = deepcopy(corpus["adaptation"])
    bad[0]["partition"] = "promotion"
    with pytest.raises(ValueError, match="permitted"):
        select_training(corpus["train"], bad, corpus["train_val"], "FINE_TUNE", workload)
    bad[0]["partition"] = "adaptation"
    bad[0]["group"] = corpus["train_val"][0]["group"]
    with pytest.raises(ValueError, match="leakage"):
        select_training(corpus["train"], bad, corpus["train_val"], "FINE_TUNE", workload)


def decision_fixture(adaptation):
    active = {"model_id": KEY, "model_version": "1", "deployment_generation": 1, "checkpoint_sha256": "test"}
    config = api.policy()
    cost = estimate("FINE_TUNE", api.CONFIG, adaptation["images"], api.ANCHORS)
    decision = SimpleNamespace(id=KEY, session_id=KEY, frontier=99, snapshot={
        "model": active.copy(), "policy": config, "frontier_at": STAMP.isoformat(), "selected_action": "FINE_TUNE",
        "state": "recommended", "evidence": {"adaptation": deepcopy(adaptation)},
        "options": {"FINE_TUNE": {"eligible": True, "estimate": cost}},
    })
    return decision, SimpleNamespace(approved_at=STAMP, reservation=cost["resources"]), active


def manifest_data(samples, **counts):
    return {**counts, "released_samples": samples, "dataset_id": DATASET_ID, "manifest_sha256": "f" * 64,
            "historical_ready": True, "historical_manifests": {key: value[1] for key, value in FROZEN.items()}}


def test_contract_requires_approval_and_rejects_stale_unreleased_and_invalid_budget():
    data = synthetic_evidence()["adaptation"]
    adaptation = manifest_data(data["released_samples"],
                               **{key: data[key] for key in ("images", "groups", "class_boxes")})
    decision, approval, active = decision_fixture(adaptation)
    assert api.check_approval(decision, approval, active, api.policy(), adaptation)["action"] == "FINE_TUNE"
    with pytest.raises(ValueError, match="approved recommendation"):
        api.check_approval(decision, None, active, api.policy(), adaptation)
    with pytest.raises(ValueError, match="deployment generation"):
        api.check_approval(decision, approval, {**active, "deployment_generation": 2}, api.policy(), adaptation)
    with pytest.raises(ValueError, match="provenance"):
        api.check_approval(decision, approval, active, api.policy(), {**adaptation, "released_samples": []})
    changed = deepcopy(adaptation)
    changed["released_samples"][0]["file_sha256"] = "a" * 64
    with pytest.raises(ValueError, match="provenance"):
        api.check_approval(decision, approval, active, api.policy(), changed)
    approval.reservation = {"gpu_minutes": 0}
    with pytest.raises(ValueError, match="reservation"):
        api.check_approval(decision, approval, active, api.policy(), adaptation)
    decision.snapshot["evidence"]["adaptation"]["released_samples"][0]["released_at"] = "2000-01-03T00:00:00Z"
    with pytest.raises(ValueError, match="frontier"):
        api.check_approval(decision, approval, active, api.policy(), adaptation)


def test_persisted_preparation_is_idempotent(tmp_path, monkeypatch, corpus):
    engine = create_engine(f"sqlite:///{tmp_path / 'jobs.db'}")
    Base.metadata.create_all(engine)
    factory = sessionmaker(engine, expire_on_commit=False)
    samples = [{k: row[k] for k in ("id", "group", "file_sha256")} | {
        "released_at": STAMP.isoformat(), "class_boxes": [sum(b[0] == c for b in row["boxes"]) for c in range(4)]
    } for row in corpus["adaptation"]]
    released = manifest_data(samples, images=5, groups=5, class_boxes=[1] * 4)
    decision, approval, active = decision_fixture(released)
    parent = tmp_path / "parent.pt"
    parent.write_bytes(b"synthetic checkpoint placeholder")
    decision.snapshot["model"]["checkpoint_sha256"] = active["checkpoint_sha256"] = sha(parent)
    monkeypatch.setattr(api, "Session", factory)
    monkeypatch.setattr(api, "deployment", lambda *args, **kwargs: active)
    monkeypatch.setattr(api, "budgets", lambda db: {"caps": approval.reservation,
                                                  "used": dict.fromkeys(approval.reservation, 0),
                                                  "reserved": approval.reservation})
    monkeypatch.setattr(api, "adaptation_data", lambda *args: released)
    monkeypatch.setattr(api, "catalog", lambda db: ("f" * 64, {x["id"]: x for x in corpus["adaptation"]}))
    monkeypatch.setattr(api, "frozen_rows", lambda root: corpus)
    monkeypatch.setattr(api, "run_checkpoint", lambda key: parent)
    monkeypatch.setattr(api, "MODEL_ROOT", tmp_path)
    dataset = tmp_path / DATASET_ID
    dataset.mkdir()
    manifest = adaptation_provenance(dataset, corpus["adaptation"])
    released["manifest_sha256"] = manifest["adaptation_manifest_sha256"]
    decision.snapshot["evidence"]["adaptation"]["manifest_sha256"] = released["manifest_sha256"]
    for item in ("images", "labels"):
        (tmp_path / item).rename(dataset / item)
    monkeypatch.setattr(api, "ARTIFACT_ROOT", tmp_path)
    with factory.begin() as db:
        db.add_all([ReplaySession(id=KEY, status="complete", position=99, plan=[], history=[], config={}),
                    TrainingRun(id=KEY, status="validated", origin="external_gpu", config={},
                                evidence={"mlflow": {"version": "1", "run_id": "test"}}),
                    AdaptationDecision(id=KEY, session_id=KEY, fingerprint="x", frontier=99,
                                       decided_at=STAMP, snapshot=decision.snapshot),
                    AdaptationApproval(decision_id=KEY, approved_at=STAMP, reservation=approval.reservation)])
    client = TestClient(app)
    url = f"/api/v1/adaptation/decisions/{KEY}/prepare"
    first = client.post(url)
    assert first.status_code == 200, first.text
    job = first.json()
    assert job["state"] == "ready", job["error"]
    assert client.post(url).json() == job
    assert client.get(f"/api/v1/adaptation/jobs/{job['id']}/package").status_code == 200
    parent.write_bytes(b"changed")
    assert client.post(url).status_code == 409
    active["deployment_generation"] = 2
    assert client.get(f"/api/v1/adaptation/jobs/{job['id']}/package").status_code == 409


def test_job_state_requires_import_and_validation_before_completion():
    job = AdaptationJob(state="preparing")
    transition(job, "ready")
    with pytest.raises(ValueError, match="transition"):
        transition(job, "completed")
    for state in ("external_execution", "result_imported", "validating", "rejected"):
        transition(job, state)
    with pytest.raises(ValueError, match="transition"):
        transition(job, "ready")



def test_research_draft_reservation_boundary_and_idempotency(tmp_path, monkeypatch):
    engine = create_engine(f"sqlite:///{tmp_path / 'research.db'}")
    Base.metadata.create_all(engine)
    factory = sessionmaker(engine, expire_on_commit=False)
    root = tmp_path / DATASET_ID
    corpus = build_corpus(root, (60, 60, 374))
    provenance = adaptation_provenance(root, corpus["adaptation"])
    released = manifest_data(provenance["released_samples"], images=60, groups=60, class_boxes=[12] * 4)
    released["manifest_sha256"] = provenance["adaptation_manifest_sha256"]
    decision, _, active = decision_fixture(released)
    parent = tmp_path / "parent.pt"
    parent.write_bytes(b"research fixture checkpoint")
    decision.snapshot.update(selected_action="RETAIN_MODEL", state="retained")
    decision.snapshot["model"]["checkpoint_sha256"] = active["checkpoint_sha256"] = sha(parent)
    scope = json.loads(api.RESEARCH_AUTHORIZATION.read_bytes())
    scope.update(authorization_id="fixture-owner-preparation", context_decision_id=KEY,
                 session_id=KEY, frontier=99, cutoff=STAMP.isoformat(), parent=active.copy(),
                 adaptation_manifest_sha256=released["manifest_sha256"],
                 ledger_sha256=api.digest(released["released_samples"]),
                 roster_sha256=api.digest(sorted(row["id"] for row in corpus["adaptation"])),
                 rehearsal_sha256=api.digest(sorted(row["id"] for row in corpus["train"])),
                 internal_validation_ids_sha256=api.digest(sorted(row["id"] for row in corpus["train_val"])))
    scope_path = tmp_path / "authorization.json"
    scope_path.write_bytes(json_bytes(scope))
    monkeypatch.setattr(api, "RESEARCH_AUTHORIZATION", scope_path)
    monkeypatch.setattr(api, "Session", factory)
    monkeypatch.setattr(api, "deployment", lambda *args, **kwargs: active)
    monkeypatch.setattr(api, "adaptation_data", lambda *args: released)
    monkeypatch.setattr(api, "catalog", lambda db: (released["manifest_sha256"], {x["id"]: x for x in corpus["adaptation"]}))
    monkeypatch.setattr(api, "frozen_rows", lambda root: corpus)
    monkeypatch.setattr(api, "run_checkpoint", lambda key: parent)
    monkeypatch.setattr(api, "ARTIFACT_ROOT", tmp_path)
    monkeypatch.setattr(api, "MODEL_ROOT", tmp_path)
    config = api.CONFIG.model_copy(update=scope["caps"])
    monkeypatch.setattr(api, "CONFIG", config)
    monkeypatch.setattr(policy_api, "CONFIG", config)
    with factory.begin() as db:
        db.add_all([ReplaySession(id=KEY, status="complete", position=99, plan=[], history=[], config={}),
                    TrainingRun(id=KEY, status="validated", origin="external_gpu", config={},
                                evidence={"mlflow": {"version": "1", "run_id": "test"}}),
                    AdaptationDecision(id=KEY, session_id=KEY, fingerprint="research-context", frontier=99,
                                       decided_at=STAMP, snapshot=decision.snapshot)])
    client = TestClient(app)
    url = "/api/v1/adaptation/research/prepare"
    assert client.post(f"/api/v1/adaptation/decisions/{KEY}/prepare").status_code == 409
    assert client.post(url, json={"authorization_id": "wrong"}).status_code == 409
    body = {"authorization_id": scope["authorization_id"]}
    assert client.post(url, json={**body, "sample_ids": ["protected"]}).status_code == 422
    original = released
    released = deepcopy(released)
    released["released_samples"][0]["released_at"] = "2000-01-03T00:00:00Z"
    assert client.post(url, json=body).status_code == 409
    released = original
    first = client.post(url, json=body)
    assert first.status_code == 200, first.text
    job = first.json()
    assert job["state"] == "ready", job["error"]
    assert job["origin"] == "operator_research" and job["decision_id"] is None
    assert job["contract"]["recommendation_id"] is None and not job["contract"]["execution_authorized"]
    assert not job["research_reservation"] and not job["research_resource_receipt"]
    assert client.post(url, json=body).json() == job
    assert client.get(f"/api/v1/adaptation/jobs/{job['id']}/package").status_code == 409
    with factory() as db:
        assert db.get(AdaptationDecision, KEY).snapshot["selected_action"] == "RETAIN_MODEL"
        assert not any(policy_api.budgets(db)["reserved"].values())
        with pytest.raises(ValueError, match="separate package-bound approval"):
            transition(db.get(AdaptationJob, job["id"]), "external_execution")
    execution = f"/api/v1/adaptation/jobs/{job['id']}/authorize-execution"
    assert client.post(execution).status_code == 409
    grant = {"execution_authorization_id": "synthetic-owner-execution", "authorized_by": "project_owner",
             "job_id": job["id"], "contract_sha256": api.digest(job["contract"]),
             "package_sha256": job["package"]["sha256"], "resources": scope["proposed_reservation"]}
    execution_path = tmp_path / "execution.json"
    execution_path.write_bytes(json_bytes(grant))
    monkeypatch.setattr(api, "RESEARCH_EXECUTION", execution_path)
    monkeypatch.setattr(api, "now", lambda: STAMP)
    approval = client.post(execution)
    assert approval.status_code == 200, approval.text
    assert client.post(execution).json() == approval.json()
    jobs_url = f"/api/v1/adaptation/jobs/{job['id']}"
    assert client.get(jobs_url + "/execution-receipt").json() == approval.json()
    assert client.get(jobs_url + "/package").status_code == 200
    with factory.begin() as db:
        row = db.get(AdaptationJob, job["id"])
        assert row.state == "external_execution"
        assert db.get(AdaptationDecision, KEY).snapshot["selected_action"] == "RETAIN_MODEL"
        reserved = policy_api.budgets(db)
        assert reserved["research"]["reserved"]["gpu_minutes"] == 10
        assert reserved["used"]["gpu_minutes"] == 0
        assert reserved["remaining"]["gpu_minutes"] == 5
        row.research_resource_receipt = {"completed_at": "2000-01-03T00:00:00Z",
                                         "actual_resources": {"gpu_minutes": 3, "cpu_minutes": 1, "labels": 0}}
        db.flush()
        settled = policy_api.budgets(db)
        assert settled["research"]["used"]["gpu_minutes"] == 3
        assert settled["policy"]["used"]["gpu_minutes"] == 0
        assert settled["reserved"]["gpu_minutes"] == 0
        assert policy_api.budgets(db, STAMP)["reserved"]["gpu_minutes"] == 10
    active["deployment_generation"] = 2
    assert client.post(url, json=body).status_code == 409
    assert client.post(execution).status_code == 409


def test_research_mlflow_attribution_is_separate_and_execution_gated():
    result = {"origin": "external_gpu", "initiation_mode": "operator_research", "job_id": KEY}
    with pytest.raises(ValueError, match="execution contract"):
        mlflow_attribution(KEY, result)
    experiment, tags = mlflow_attribution(KEY, result, {**result, "execution_authorized": True})
    assert experiment == "TexDrift exploratory adaptation"
    assert tags["texdrift.p8_policy_accounting"] == "exclude"


@pytest.mark.parametrize("box", [[0, 1, 1, 11, 5], [4, 1, 1, 5, 5], [0, 5, 1, 1, 5]])
def test_research_rejects_invalid_adaptation_box(tmp_path, corpus, box):
    rows = corpus["adaptation"]
    rows[0]["boxes"] = [box]
    provenance = adaptation_provenance(tmp_path, rows)
    with pytest.raises(ValueError, match="Invalid adaptation box"):
        adaptation_annotations(tmp_path, rows, provenance)
