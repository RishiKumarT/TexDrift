from copy import deepcopy
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from texdrift import adaptation_api as api
from texdrift.adaptation_evidence import project, validate_released_support
from texdrift.adaptation_policy import PolicyConfig, capacity, decide
from texdrift.adaptation_store import AdaptationApproval, AdaptationDecision, AdaptationLabel
from texdrift.adaptation_verification import ANCHORS, synthetic_evidence
from texdrift.api import app
from texdrift.db import Base, Dataset
from texdrift.drift_api import DriftAnalysis
from texdrift.model_store import Deployment, TrainingRun
from texdrift.replay_store import ReplayEvent, ReplaySession
from texdrift.training_data import DATASET_ID, FROZEN

MODEL = {"model_id": "model-id", "deployment_generation": 1, "model_version": "1"}
SID = "821d5101-e42e-4126-bebc-b072d66279a1"
STAMP = datetime(2000, 1, 1, tzinfo=timezone.utc)


def evaluate(evidence, config=None):
    config = config or PolicyConfig(gpu_minutes=60)
    return decide(evidence, config, capacity(config), ANCHORS)


def test_stable_and_unlabelled_drift_remain_non_training():
    evidence = synthetic_evidence()
    evidence["performance"] = None
    assert evaluate(evidence)["selected_action"] == "RETAIN_MODEL"
    evidence["drift"] = [{"category": "visual"}]
    outcome = evaluate(evidence)
    assert outcome["selected_action"] == "COLLECT_LABELS"
    assert not outcome["options"]["FINE_TUNE"]["eligible"]


def test_adaptation_conservative_resource_and_history_gates():
    evidence = synthetic_evidence()
    fine = evaluate(evidence)
    assert fine["selected_action"] == "FINE_TUNE"
    assert fine == evaluate(deepcopy(evidence))
    assert not fine["options"]["FULL_RETRAIN"]["eligible"]
    assert evaluate(evidence, PolicyConfig())["state"] == "blocked"
    assert evaluate(evidence, PolicyConfig(labels=0))["state"] == "blocked"
    cpu = evaluate(evidence, PolicyConfig(venue="local_cpu", labels=0))
    assert cpu["options"]["FINE_TUNE"]["estimate"]["resources"] is None
    assert cpu["state"] == "blocked"
    evidence["history"]["failed_fine_tune"] = True
    assert evaluate(evidence)["selected_action"] == "FULL_RETRAIN"
    evidence["audit"]["affected"] = [0]
    assert not evaluate(evidence)["options"]["FULL_RETRAIN"]["eligible"]


def test_insufficient_labels_and_recalibration_diagnostic():
    evidence = synthetic_evidence()
    evidence["audit"]["groups"] = 3
    assert evaluate(evidence)["selected_action"] == "COLLECT_LABELS"
    evidence["reliability"] = {"disjoint": True, "images": 100, "matched": 30, "unmatched": 30,
                               "ranking_localization_ok": True, "threshold_tradeoff_supported": True}
    assert not evaluate(evidence)["options"]["RECALIBRATE_CONFIDENCE"]["eligible"]
    evidence["reliability"]["fit_cpu_minutes"] = .5
    assert evaluate(evidence)["selected_action"] == "RECALIBRATE_CONFIDENCE"


def test_cooldown_duplicate_and_pending_block_intervention():
    for key in ("cooldown", "duplicate", "pending"):
        evidence = synthetic_evidence()
        evidence["history"][key] = True
        outcome = evaluate(evidence)
        assert not outcome["options"]["FINE_TUNE"]["eligible"]
        assert outcome["state"] == "blocked"


def report(frontier=30):
    audit = {"supported_loss": True, "recall_loss": .15, "loss_lower_bound": .04, "comparable_defects": 12,
             "comparable_recall": .1, "reference_expected_recall": .25, "class_coverage": 1.,
             "class_totals": [{"tp": 1, "fn": 11}] * 4}
    base = {**MODEL, "state": "DRIFT_CONFIRMED", "operational": True, "sequence": 25,
            "persistence_checks": 2, "severity_effect_floors": 2, "evidence": [{"signal": "fixture"}]}
    episodes = [{**base, "id": "audit", "category": "performance", "algorithm": "LabelAudit"},
                {**base, "id": "shadow", "category": "visual", "algorithm": "ADWIN"},
                {**base, "id": "future", "category": "visual", "algorithm": "PageHinkley", "sequence": 31}]
    timeline = [{**MODEL, "sequence": i, "released_sources": [i - 2] if i > 2 else [],
                 "completed_audits": [audit] if i in (14, 26) else []} for i in range(1, frontier + 1)]
    return {"processed": frontier, "episodes": episodes, "timeline": timeline, "policy_id": "p4-operational-v1"}


def test_projection_no_alarm_dependency_and_no_future_or_scenario_inputs():
    snapshot = report()
    samples = {i: {"id": str(i), "group": str(i % 5)} for i in range(1, 25)}
    reference = [{"tp": 5, "fn": 15}] * 4
    evidence = project(snapshot, MODEL, 30, samples, reference)
    assert evidence["performance"]["supported_loss"] and evidence["audit"]["blocks"] == 2
    assert evidence["drift"] == []
    assert {row["id"] for row in evidence["episodes"]} == {"audit"}
    snapshot["scenario"] = "stable"
    snapshot["onset"] = 2
    samples[34] = {"id": "future", "group": "future"}
    snapshot["timeline"][-1]["released_sources"].append(34)
    assert project(snapshot, MODEL, 30, samples, reference) == evidence
    result = evaluate({**synthetic_evidence(), **evidence})
    assert result["causation"] == "not_established"
    assert result["selected_action"] == "COLLECT_LABELS"


def test_api_idempotency_as_of_and_stale_approval(tmp_path, monkeypatch):
    engine = create_engine(f"sqlite:///{tmp_path / 'policy.db'}")
    Base.metadata.create_all(engine)
    factory = sessionmaker(engine, expire_on_commit=False)
    monkeypatch.setattr(api, "Session", factory)
    synthetic = synthetic_evidence()
    samples = synthetic["adaptation"]["released_samples"]
    late_id = "f" * 24
    inventory = {sample["id"]: {**sample, "boxes": [[class_id, 0, 0, 1, 1]
                                                   for class_id, count in enumerate(sample["class_boxes"])
                                                   for _ in range(count)]} for sample in samples}
    inventory[late_id] = {"id": late_id, "group": "late", "file_sha256": "f" * 64, "boxes": [[0, 0, 0, 1, 1]]}
    monkeypatch.setattr(api, "catalog", lambda db: ("adaptation-manifest", inventory))
    monkeypatch.setattr(api, "audit_sources", lambda *args: {})
    config = PolicyConfig(gpu_minutes=60, labels=247)
    monkeypatch.setattr(api, "CONFIG", config)
    with factory.begin() as db:
        db.add_all([
            Dataset(id=DATASET_ID, status="ready", spec={},
                    report={"partitions": {name: {"manifest_sha256": data[1]} for name, data in FROZEN.items()}}),
            TrainingRun(id=MODEL["model_id"], status="ready", origin="external_gpu", config={},
                        evidence={"checkpoint_sha256": "checkpoint", "mlflow": {"version": "1"}}),
            Deployment(id=1, run_id=MODEL["model_id"], generation=1),
            ReplaySession(id=SID, status="paused", config={}, plan=[], history=[], position=30),
            ReplayEvent(session_id=SID, sequence=30, processed_at=STAMP, release_sequence=33, observation=MODEL),
            DriftAnalysis(session_id=SID, frontier=30, config={"reference": {}}, report=report()),
            AdaptationLabel(sample_id=late_id, manifest_sha256="adaptation-manifest",
                            released_at=STAMP + timedelta(minutes=3)),
        ])
    client = TestClient(app)
    url = f"/api/v1/adaptation/sessions/{SID}/evaluate"
    with monkeypatch.context() as malformed:
        malformed.setattr(api, "adaptation_data", lambda *args: {"images": 0})
        invalid = client.post(url)
        assert invalid.status_code == 409
        assert "identities are required" in invalid.json()["detail"]
        with factory() as db:
            assert db.query(AdaptationDecision).count() == 0
    first = client.post(url)
    assert first.status_code == 200, first.text
    value = first.json()
    assert value["budget"]["used"]["labels"] == 0
    assert value["selected_action"] == "RETAIN_MODEL"
    assert value["evidence"]["adaptation"]["released_samples"] == []
    assert client.post(url).json()["id"] == value["id"]
    assert client.post("/api/v1/adaptation/labels/release", json={"sample_ids": ["promotion"]}).status_code == 422
    with factory.begin() as db:
        db.add_all([AdaptationLabel(sample_id=sample["id"], manifest_sha256="adaptation-manifest",
                                    released_at=STAMP + timedelta(minutes=1)) for sample in samples])
    assert client.post(url).json() == value
    with factory.begin() as db:
        db.get(ReplaySession, SID).position = 31
        db.add(ReplayEvent(session_id=SID, sequence=31, processed_at=STAMP + timedelta(minutes=2),
                           release_sequence=34, observation=MODEL))
        analysis = db.get(DriftAnalysis, SID)
        analysis.frontier = 31
        analysis.report = report(31)
    monkeypatch.setattr(api, "project", lambda *args: {
        "drift": [], "performance": synthetic["performance"], "audit": synthetic["audit"],
        "episodes": [{"id": "audit"}],
    })
    recommended = client.post(url)
    assert recommended.status_code == 200, recommended.text
    new_decision = recommended.json()
    assert new_decision["selected_action"] == "FINE_TUNE"
    assert new_decision["budget"]["used"]["labels"] == 205
    assert len(new_decision["evidence"]["adaptation"]["released_samples"]) == 205
    approval_url = f'/api/v1/adaptation/decisions/{new_decision["id"]}/approve'
    original_adaptation_data = api.adaptation_data
    with monkeypatch.context() as drifted:
        drifted.setattr(api, "adaptation_data", lambda *args: {
            **original_adaptation_data(*args), "manifest_sha256": "different",
        })
        assert client.post(approval_url).status_code == 409
    accepted = client.post(approval_url)
    assert accepted.status_code == 200, accepted.text
    assert client.post(approval_url).json() == accepted.json()
    assert client.get("/api/v1/adaptation/budgets").json()["used"]["gpu_minutes"] == 0
    with factory.begin() as db:
        assert len(list(db.query(AdaptationApproval))) == 1
        db.get(Deployment, 1).generation = 2
    assert client.post(approval_url).status_code == 409
    assert client.post(url).status_code == 409



def test_adaptation_catalog_grants_respect_cutoff(tmp_path, monkeypatch):
    engine = create_engine(f"sqlite:///{tmp_path / 'grants.db'}")
    Base.metadata.create_all(engine)
    factory = sessionmaker(engine)
    early, late, other = (f"{i:024x}" for i in range(3))
    inventory = {sample: {"id": sample, "group": "g", "file_sha256": sample.zfill(64), "boxes": [[0, 0, 0, 1, 1]]}
                 for sample in (early, late, other)}
    monkeypatch.setattr(api, "catalog", lambda db: ("adaptation-manifest", inventory))
    partitions = {name: {"manifest_sha256": data[1]} for name, data in FROZEN.items()}
    with factory.begin() as db:
        db.add(Dataset(id=DATASET_ID, status="ready", spec={}, report={"partitions": partitions}))
        db.add_all([
            AdaptationLabel(sample_id=early, manifest_sha256="adaptation-manifest",
                            released_at=STAMP - timedelta(seconds=1)),
            AdaptationLabel(sample_id=late, manifest_sha256="adaptation-manifest",
                            released_at=STAMP + timedelta(seconds=1)),
            AdaptationLabel(sample_id=other, manifest_sha256="unrelated-manifest",
                            released_at=STAMP - timedelta(seconds=1)),
        ])
    with factory() as db:
        payload = api.adaptation_data(db, STAMP)
        assert payload["images"] == 1 and payload["class_boxes"] == [1, 0, 0, 0]
        assert payload["historical_ready"]
        assert [row["id"] for row in payload["released_samples"]] == [early]


def test_released_support_rejects_aggregate_drift_duplicates_and_future_grants():
    evidence = synthetic_evidence()["adaptation"]
    validate_released_support(evidence, STAMP)
    malformed = {**evidence, "images": evidence["images"] + 1}
    with pytest.raises(ValueError, match="aggregates"):
        validate_released_support(malformed, STAMP)
    samples = evidence["released_samples"]
    with pytest.raises(ValueError, match="duplicate"):
        validate_released_support({**evidence, "released_samples": [*samples, samples[0]]}, STAMP)
    with pytest.raises(ValueError, match="frontier"):
        validate_released_support(evidence, STAMP - timedelta(seconds=1))
