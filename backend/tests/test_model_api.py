from io import BytesIO
from types import SimpleNamespace
from uuid import uuid4

from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from texdrift import model_api
from texdrift.adaptation_jobs_store import AdaptationJob
from texdrift.api import app
from texdrift.db import Base
from texdrift.model_store import Deployment, TrainingRun
from texdrift.replay_store import now


def test_active_model_and_inference_contract(tmp_path, monkeypatch):
    engine = create_engine(f"sqlite:///{tmp_path / 'models.db'}")
    Base.metadata.create_all(engine)
    factory = sessionmaker(engine, expire_on_commit=False)
    monkeypatch.setattr(model_api, "Session", factory)
    with factory.begin() as session:
        session.add(Deployment(id=1, generation=0))
    client = TestClient(app)
    assert client.post("/api/v1/inspection/image", files={"file": ("bad.jpg", b"bad")}).status_code == 422
    content = BytesIO()
    Image.new("RGB", (25, 15)).save(content, "PNG")
    files = {"file": ("valid.png", content.getvalue(), "image/png")}
    assert client.post("/api/v1/inspection/image", files=files).status_code == 409
    assert client.post("/api/v1/inspection/dataset/final_score/" + "a" * 24).status_code == 404
    run_id = str(uuid4())
    assert client.post(f"/api/v1/models/{run_id}/activate").status_code == 409

    with factory.begin() as session:
        session.add(TrainingRun(id=run_id, status="validated", origin="external_gpu", config={},
                                evidence={"mlflow": {"version": "1"}, "checkpoint_sha256": "fixture"}))
    empty = SimpleNamespace(tolist=lambda: [])
    detector = SimpleNamespace(predict=lambda *a, **kw: [
        SimpleNamespace(boxes=SimpleNamespace(xyxy=empty, cls=empty, conf=empty))
    ])
    monkeypatch.setattr(model_api, "cached_detector", lambda *args: detector)
    assert client.post(f"/api/v1/models/{run_id}/activate").json()["generation"] == 1
    assert client.post(f"/api/v1/models/{run_id}/activate").json()["generation"] == 1
    result = client.post("/api/v1/inspection/image", files=files)
    assert result.status_code == 200
    assert result.json()["predictions"] == []
    assert result.json()["model_id"] == run_id
    assert result.json()["width"] == 25


def test_research_promotion_rollback_and_stale_generation(tmp_path, monkeypatch, request):
    engine = create_engine(f"sqlite:///{tmp_path / 'deployment.db'}")
    Base.metadata.create_all(engine)
    factory = sessionmaker(engine, expire_on_commit=False)
    monkeypatch.setattr(model_api, "Session", factory)
    preflighted = []
    monkeypatch.setattr(model_api, "preflight_deployment", lambda run: preflighted.append(run.id))
    incumbent, candidate = str(uuid4()), str(uuid4())
    model_api.cached_detector.cache_clear()
    request.addfinalizer(model_api.cached_detector.cache_clear)
    loaded = []
    empty = SimpleNamespace(tolist=lambda: [])
    detector = SimpleNamespace(predict=lambda *args, **kwargs: [
        SimpleNamespace(boxes=SimpleNamespace(xyxy=empty, cls=empty, conf=empty))
    ])
    monkeypatch.setattr(model_api, "sha", lambda path: "incumbent" if path.parent.parent.name == incumbent else "candidate")
    monkeypatch.setattr(model_api, "setup_runtime", lambda *args: None)

    def load(path):
        loaded.append(path.parent.parent.name)
        return detector

    monkeypatch.setattr(model_api, "load_detector", load)
    protocol = model_api.RESEARCH_PROTOCOL
    receipt = {"result_sha256": "result-hash"}
    report = {"protocol_sha256": protocol, "cohort": "promotion",
              "gates": dict.fromkeys(model_api.RESEARCH_GATES, True)}
    evidence = {"mlflow": {"version": "3"}, "checkpoint_sha256": "candidate",
                "initiation_mode": "operator_research", "research_validation": report,
                "research_resource_receipt": receipt, "result_sha256": "result-hash"}
    with factory.begin() as session:
        session.add(TrainingRun(id=incumbent, status="validated", origin="external_gpu", config={},
                                evidence={"mlflow": {"version": "1"}, "checkpoint_sha256": "incumbent"}))
        session.add(TrainingRun(id=candidate, status="validated", origin="external_gpu", config={}, evidence=evidence))
        session.add(AdaptationJob(id=candidate, origin="operator_research", state="completed",
                                  created_at=now(), research_resource_receipt=receipt, contract={
                                      "validation_protocol_sha256": protocol,
                                      "parent": {"model_id": incumbent, "deployment_generation": 1,
                                                 "checkpoint_sha256": "incumbent"},
                                  }))
        session.flush()
        session.add(Deployment(id=1, run_id=incumbent, generation=1))
    client = TestClient(app)
    models = "/api/v1/models"
    body = {"expected_active_id": incumbent, "expected_generation": 1,
            "owner_confirmation": True, "reason": "Exercise controlled lifecycle"}
    assert client.post(f"{models}/{candidate}/activate").status_code == 409
    assert client.post(f"{models}/{candidate}/promote", json={**body, "owner_confirmation": False}).status_code == 422
    assert client.post(f"{models}/{candidate}/promote", json={**body, "expected_generation": 0}).status_code == 422
    with factory.begin() as session:
        run = session.get(TrainingRun, candidate)
        gates = {**report["gates"], "clean_target_macro_gain": False}
        run.evidence = {**evidence, "research_validation": {**report, "gates": gates}}
    assert client.post(f"{models}/{candidate}/promote", json=body).status_code == 409
    assert preflighted == []
    assert client.get(models).json()["active_id"] == incumbent
    with factory.begin() as session:
        session.get(TrainingRun, candidate).evidence = evidence
    def failed_preflight(_):
        raise model_api.HTTPException(503, "Synthetic checkpoint failure")

    monkeypatch.setattr(model_api, "preflight_deployment", failed_preflight)
    assert client.post(f"{models}/{candidate}/promote", json=body).status_code == 503
    assert client.get(models).json()["generation"] == 1
    assert client.get(f"{models}/deployment/history").json() == []
    monkeypatch.setattr(model_api, "preflight_deployment", lambda run: preflighted.append(run.id))
    before = model_api.inspect_pixels(Image.new("RGB", (64, 64)))
    assert (before["model_id"], before["deployment_generation"]) == (incumbent, 1)
    assert client.post(f"{models}/{candidate}/promote", json=body).json()["generation"] == 2
    after = model_api.inspect_pixels(Image.new("RGB", (64, 64)))
    assert (after["model_id"], after["deployment_generation"]) == (candidate, 2)
    assert client.post(f"{models}/{candidate}/promote", json=body).status_code == 409
    rollback = {**body, "expected_active_id": candidate, "expected_generation": 2}
    assert client.post(f"{models}/deployment/rollback", json=rollback).json()["generation"] == 3
    restored = model_api.inspect_pixels(Image.new("RGB", (64, 64)))
    assert (restored["model_id"], restored["deployment_generation"]) == (incumbent, 3)
    assert loaded == [incumbent, candidate, incumbent]
    assert client.get(models).json()["active_id"] == incumbent
    assert client.post(f"{models}/deployment/rollback", json=rollback).status_code == 409
    assert client.post(f"{models}/{candidate}/promote", json={**body, "expected_generation": 3}).status_code == 409
    assert preflighted == [candidate, incumbent]
    history = client.get(f"{models}/deployment/history").json()
    assert [(row["action"], row["generation"]) for row in history] == [("rollback", 3), ("promote", 2)]
