from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from texdrift import drift_api
from texdrift.api import app
from texdrift.db import Base
from texdrift.drift_engine import ALGORITHMS, SIGNALS, Channel, analyze, counts, fit, parameters
from texdrift.replay_store import ReplaySession


def reference():
    return {
        "reference_id": "ref", "encoder": {"name": "fixture"}, "centroid": [1., 0.],
        "prediction": {"model_id": "v1", "model_version": "1", "deployment_generation": 1,
                       "imgsz": 640, "class_counts": [0, 0, 0, 0], "confidence_histogram": [0] * 10},
        "performance": counts([{"tp": 2, "fp": 0, "fn": 0}] * 20),
        "parameters": {k: parameters([.5 if k == "brightness" else 0] * 50, f)
                       for k, (_, f) in SIGNALS.items()},
        "manifest_sha256": "development-fixture",
    }


def trace(values):
    clock = datetime(2000, 1, 1, tzinfo=timezone.utc)
    rows = []
    for i, brightness in enumerate(values, 1):
        rows.append({
            "sequence": i, "processed_at": (clock + timedelta(seconds=i)).isoformat(),
            "label_release_sequence": i + 3,
            "released_at": (clock + timedelta(seconds=i + 3.01)).isoformat(),
            "performance": {"tp": 0, "fn": 0, "fp": 0, "miss_fraction": None},
            "observation": {"model_id": "v1", "model_version": "1", "deployment_generation": 1, "imgsz": 640,
                            "logical_seconds": i - 1, "encoder": {"name": "fixture"}, "embedding": [1., 0.],
                            "visual": {"brightness": brightness},
                            "signals": {"present": False, "class_counts": [0] * 4, "confidence": []}},
        })
    return rows


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_real_detectors_stationary_abrupt_gradual_and_missing(algorithm):
    stats = reference()["parameters"]["brightness"]
    for shifted in ([.99] * 120, [.01] * 120, list(.5 + i * .004 for i in range(120))):
        channel = Channel(algorithm, "brightness", "sensitive", stats)
        assert not any(channel.update(.5, seq) for seq in range(60))
        for value in (None, float("nan"), float("inf")):
            assert channel.update(value, 60) is None
        assert channel.number == 60
        assert any(channel.update(value, i) for i, value in enumerate(shifted, 61))
    disabled = Channel(algorithm, "brightness", "sensitive", parameters([.5], .06))
    assert all(disabled.update(.9, seq) is None for seq in range(100))


def test_confirmations_deduplicated_reproduced_and_resolved():
    rows = trace([.5] * 40 + [.99] * 80 + [.5] * 40)
    ref = reference()
    output = analyze(rows, ref, session_id="sample", profile="sensitive")
    assert output == analyze(rows, ref, session_id="sample", profile="sensitive")
    for algorithm in ALGORITHMS:
        events = [e for e in output["episodes"] if e["algorithm"] == algorithm and e["category"] == "visual"]
        assert len(events) == 1
        assert events[0]["sequence"] > 40 and events[0]["persistence_checks"] >= 2
        assert events[0]["state"] == "RESOLVED"
    assert not analyze(trace([.5] * 80), ref, session_id="stable")["episodes"]


def test_future_labels_and_scenario_fields_do_not_change_earlier_snapshots():
    rows = trace([.5] * 20)
    ref = reference()
    before = analyze(rows, ref, session_id="s")
    for row in rows[9:]:
        row["performance"] = {"tp": 0, "fn": 10, "fp": 0, "miss_fraction": 1.0}
        row["scenario"] = "fabric_appearance"
        row["intended_onset"] = 2
    after = analyze(rows, ref, session_id="s")
    assert before["timeline"][:13] == after["timeline"][:13]
    assert before["timeline"][0]["impact"]["precision"] is None
    assert before["timeline"][0]["impact"]["recall"] is None
    assert after["timeline"][-1]["impact"]["defects"] > 0
    assert all(index <= t["sequence"] - 4 for t in after["timeline"] for index in t["released_sources"])


def test_generation_change_disables_old_prediction_reference():
    rows = trace([.5] * 30)
    for row in rows[15:]:
        row["observation"]["deployment_generation"] = 2
        row["observation"]["model_version"] = "2"
    result = analyze(rows, reference(), session_id="new")
    latest = result["timeline"][-1]
    assert latest["states"]["ADWIN:prediction"] == "UNAVAILABLE"
    assert latest["signals"]["defect_presence"] is None
    assert latest["signals"]["embedding_distance"] == 0
    with pytest.raises(ValueError, match="contiguous"):
        analyze(rows[1:], reference(), session_id="unsequenced")


def test_persisted_analysis_is_idempotent_and_reference_is_explicit(tmp_path, monkeypatch):
    engine = create_engine(f"sqlite:///{tmp_path / 'drift.db'}")
    Base.metadata.create_all(engine)
    factory = sessionmaker(engine, expire_on_commit=False)
    monkeypatch.setattr(drift_api, "Session", factory)
    monkeypatch.setattr(drift_api, "CALIBRATION", tmp_path / "absent.json")
    monkeypatch.setattr(drift_api, "reference_fit", lambda db, key: reference())
    monkeypatch.setattr(drift_api, "rows", lambda db, key: trace([.5] * 12))
    sid = "c0f187c3-1fe5-49cd-ad5e-96b219915d33"
    with factory.begin() as db:
        db.add(ReplaySession(id=sid, status="paused", position=12, plan=[], history=[],
                             config={"manifest_sha256": "development-fixture"}))
    client = TestClient(app)
    url = f"/api/v1/drift/sessions/{sid}"
    assert client.post(url + "/refresh?revision=false").status_code == 409
    with factory.begin() as db:
        db.get(ReplaySession, sid).reference_id = "ref"
    first = client.post(url + "/refresh?revision=false")
    assert first.status_code == 200 and first.json()["processed"] == 12
    assert client.post(url + "/refresh?revision=false").json() == first.json()
    assert client.get(url).json() == first.json()


def test_reference_reconstruction_rejects_mismatched_centroid_and_prediction_totals():
    expected = reference()
    rows = trace([.5] * 20)
    record = {"id": "ref", "visual": {"centroid": expected["centroid"], "encoder": expected["encoder"]},
              "prediction": expected["prediction"],
              "provenance": {"count": len(rows), "manifest_sha256": expected["manifest_sha256"]}}
    built = fit(record, rows)
    assert built == fit(record, rows)
    assert built["parameters"]["brightness"]["n"] == 20
    assert built["parameters"]["confidence_distance"]["n"] == 0
    assert built["parameters"]["miss_fraction"]["n"] == 0
    assert built["performance"]["recall"] is None
    rows[0]["observation"]["signals"]["class_counts"][0] = 1
    with pytest.raises(ValueError, match="histograms"):
        fit(record, rows)
    rows[0]["observation"]["embedding"] = [0., 1.]
    with pytest.raises(ValueError, match="centroid"):
        fit(record, rows)
