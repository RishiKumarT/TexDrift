from uuid import uuid4

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from texdrift import api
from texdrift.db import Base, Dataset


def test_register_list_read_export_and_sealed_access(tmp_path, monkeypatch):
    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}")
    Base.metadata.create_all(engine)
    session_factory = sessionmaker(engine, expire_on_commit=False)
    monkeypatch.setattr(api, "Session", session_factory)
    monkeypatch.setattr(api, "ARTIFACT_ROOT", tmp_path)
    sent = []
    monkeypatch.setattr(api.import_dataset, "apply_async", lambda args, retry: sent.extend(args))
    client = TestClient(api.app)

    assert client.get("/health").json() == {"status": "ok"}
    assert client.get(f"{api.PREFIX}/{uuid4()}").status_code == 404
    assert client.post(f"{api.PREFIX}/import", json={}).status_code == 422
    response = client.post(f"{api.PREFIX}/import", json={
        "name": "Fixture", "version": "test", "source": "https://example.com/data",
        "license": "test", "directory": "fixture", "format": "yolo-box", "classes": ["hole"],
    })
    assert response.status_code == 202
    dataset_id = response.json()["id"]
    assert sent == [dataset_id]
    url = f"{api.PREFIX}/{dataset_id}"
    assert response.headers["Location"] == url
    assert client.get(api.PREFIX).json()[0]["id"] == dataset_id
    assert client.get(url).json()["status"] == "queued"
    assert client.get(f"{url}/export").status_code == 409

    with session_factory.begin() as session:
        session.get(Dataset, dataset_id).status = "ready"
    destination = tmp_path / dataset_id
    destination.mkdir()
    (destination / "train.json").write_text("[]", encoding="utf-8")
    (destination / "data.yaml").write_text("{}", encoding="utf-8")
    assert client.get(f"{url}/samples").json() == {"total": 0, "items": []}
    assert client.get(f"{url}/samples?partition=final_score").status_code == 404
    assert client.get(f"{url}/images/promotion/{'a' * 24}").status_code == 404
    assert client.get(f"{url}/export").status_code == 200
    assert client.post(f"{url}/dispatch").status_code == 409
