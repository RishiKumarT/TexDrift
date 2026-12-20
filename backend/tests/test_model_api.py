from io import BytesIO
from types import SimpleNamespace
from uuid import uuid4

from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from texdrift import model_api
from texdrift.api import app
from texdrift.db import Base
from texdrift.model_store import Deployment, TrainingRun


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

