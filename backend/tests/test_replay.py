import hashlib
from types import SimpleNamespace

from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from texdrift import replay_api, replay_jobs
from texdrift.api import app
from texdrift.db import Base, Dataset
from texdrift.replay_logic import (ReplayConfig, development_cohorts, plan_stream,
                                   prediction_signals, score_predictions, transform)
from texdrift.training_data import DATASET_ID, json_bytes, sha


def fixtures():
    return [
        {"id": f"{i:024x}", "partition": "development", "group": str(i // 8),
         "image": f"images/development/{i:024x}.jpg", "file_sha256": "fixture",
         "boxes": [[i % 4, 1, 1, 8, 8]]}
        for i in range(200)
    ]


def test_frozen_order_scenarios_and_group_isolation():
    assert ReplayConfig().fps == 1.5
    clean, replay = development_cohorts(fixtures())
    assert not {r["group"] for r in clean} & {r["group"] for r in replay}
    for scenario in ("stable", "brightness_abrupt", "brightness_gradual", "contrast",
                     "class_mix", "fabric_appearance"):
        cfg = ReplayConfig(scenario=scenario, fps=2)
        plan = plan_stream(replay, cfg)
        assert plan == plan_stream(list(reversed(replay)), cfg)
        assert len({entry["sample"] for entry in plan}) == 24
        assert [entry["sequence"] for entry in plan] == list(range(1, 25))
        assert plan[-1]["logical_seconds"] == 11.5
        assert all("boxes" not in entry for entry in plan)
        if scenario == "brightness_gradual":
            assert plan[7]["factor"] == 1 and plan[8]["factor"] > plan[9]["factor"]
            assert abs(plan[15]["factor"] - .65) < 1e-9
            image = Image.new("RGB", (14, 16), (120, 120, 120))
            assert transform(image, plan[-1]).size == image.size
            assert transform(image, plan[-1]).getpixel((0, 0))[0] < 120
        if scenario == "fabric_appearance":
            groups = {row["id"]: row["group"] for row in replay}
            assert not {groups[e["sample"]] for e in plan[:8]} & {groups[e["sample"]] for e in plan[8:]}


def test_matching_counts_and_missing_confidence():
    assert prediction_signals([]) == {
        "count": 0, "present": False, "class_counts": [0, 0, 0, 0],
        "confidence": [], "mean_confidence": None, "max_confidence": None,
    }
    predictions = [{"class_id": 0, "xyxy": [0, 0, 10, 10], "confidence": value} for value in (.9, .8)]
    predictions.append({"class_id": 1, "xyxy": [0, 0, 10, 10], "confidence": .99})
    result = score_predictions(predictions, [[0, 0, 0, 10, 10], [2, 0, 0, 10, 10]])
    assert result == {"tp": 1, "fp": 2, "fn": 1, "iou": .5, "miss_fraction": .5}
    assert score_predictions(predictions, [])["miss_fraction"] is None


def test_replay_api_lifecycle_and_delayed_release(tmp_path, monkeypatch):
    engine = create_engine(f"sqlite:///{tmp_path / 'p3.db'}")
    Base.metadata.create_all(engine)
    factory = sessionmaker(engine, expire_on_commit=False)
    dataset = tmp_path / DATASET_ID
    dataset.mkdir()
    manifest = dataset / "development.json"
    rows = fixtures()
    recorded = []
    for row in rows:
        image = dataset / row["image"]
        image.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (12, 12), (72, 72, 72)).save(image)
        row["file_sha256"] = hashlib.sha256(image.read_bytes()).hexdigest()
    manifest.write_bytes(json_bytes(rows))
    with factory.begin() as db:
        db.add(Dataset(id=DATASET_ID, status="ready", spec={},
                       report={"partitions": {"development": {"manifest_sha256": sha(manifest)}}}))
    monkeypatch.setattr(replay_api, "Session", factory)
    monkeypatch.setattr(replay_jobs, "Session", factory)
    monkeypatch.setattr("texdrift.replay_store.ARTIFACT_ROOT", tmp_path)
    monkeypatch.setattr(replay_api.execute_replay, "apply_async", lambda args, retry: recorded.append(args))
    monkeypatch.setattr(replay_jobs.time, "sleep", lambda value: None)
    client = TestClient(app)
    base = "/api/v1/replay/sessions"
    assert client.post(base, json={"partition": "final_score"}).status_code == 422
    reply = client.post(base, json={"count": 4, "label_delay": 2})
    assert reply.status_code == 201
    url = base + '/' + reply.json()["id"]
    assert client.post(url + "/resume").status_code == 409
    assert client.post(url + "/start").status_code == 202
    assert client.post(url + "/pause").status_code == 202
    assert client.post(url + "/resume").status_code == 202
    replay_jobs.execute_replay(*recorded[0])  # stale task must do nothing
    assert client.get(url).json()["position"] == 0
    calls = []

    def observe(image):
        calls.append(client.get(url + "/events").json())
        return {"model_id": "fixture", "model_version": "1", "deployment_generation": 1,
                "imgsz": 640, "width": image.width, "height": image.height,
                "predictions": [], "inference_ms": 1.0}

    monkeypatch.setattr(replay_jobs, "inspect_pixels", observe)
    monkeypatch.setattr(replay_jobs, "visual_features", lambda image: ([1.0] + [0.0] * 575, {"fixture": True}, 1.0))
    replay_jobs.execute_replay(*recorded[1])
    assert client.get(url).json()["status"] == "complete"
    events = client.get(url + "/events?include_embeddings=true").json()
    assert [e["sequence"] for e in events] == [1, 2, 3, 4]
    assert [e["label_status"] for e in events] == ["available", "available", "pending", "pending"]
    assert calls[2][0]["performance"] is None  # on arrival of frame 3, before the commit
    assert calls[3][0]["performance"]["fn"] == 1
    assert events[2]["performance"] is None and events[3]["model_version"] == "1"
    assert len(events[0]["embedding"]) == 576
    assert client.get(url + "/frames/4").headers["content-type"] == "image/png"


def test_reference_reproducibility_and_attribution():
    vector = [1.0] + [0.0] * 575
    obs = {"model_id": "id", "model_version": "1", "deployment_generation": 1, "imgsz": 640,
           "embedding": vector, "encoder": {"dimensions": 576}, "visual": {"brightness": .4, "contrast": .2},
           "signals": prediction_signals([])}
    args = ([SimpleNamespace(observation=obs)] * 2, "fixture", [{"sample": "a"}, {"sample": "b"}])
    provenance, visual, prediction = replay_jobs.fit_reference(*args)
    assert (provenance, visual, prediction) == replay_jobs.fit_reference(*args)
    assert visual["centroid"] == vector and visual["centroid_distance_in_sample"]["mean"] == 0
    assert prediction["defect_positive_rate"] == 0 and prediction["model_version"] == "1"

