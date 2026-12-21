from copy import deepcopy
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from texdrift import drift_api
from texdrift.api import app
from texdrift.db import Base
from texdrift.drift_engine import digest, parameters
from texdrift.drift_performance import class_audit, class_totals, performance_block
from texdrift.drift_policy import frozen_policy, qualification_evidence, select_operational
from texdrift.drift_reassessment import numerical, numeric_settings, revised_case
from texdrift.drift_revision import DEFAULT, REVISION, SIGNALS, analyze_revision
from texdrift.replay_logic import score_predictions
from texdrift.replay_store import ReplayEvent, ReplaySession

TIME = datetime(2000, 1, 1, tzinfo=timezone.utc)
MODEL = {"model_id": "m", "model_version": "1", "deployment_generation": 1, "imgsz": 640}
ENCODER = {"id": "fixture"}
SID = "b005ed61-a45c-4275-809d-771cf73b1a43"


def fixture_reference():
    # A low-recall reference still has enough available headroom to show failure.
    baseline = class_totals([[{"tp": 2, "fn": 8}, {"tp": 8, "fn": 2},
                              {"tp": 0, "fn": 0}, {"tp": 0, "fn": 0}]] * 30)
    return {"revision": REVISION, "reference_id": "ref", "manifest_sha256": "verified-development",
            "class_performance": baseline, "encoder": ENCODER, "centroid": [1., 0.],
            "prediction": {**MODEL, "class_counts": [40, 1, 1, 1], "confidence_histogram": [1] * 10},
            "parameters": {key: parameters([.5 if key in ("brightness", "contrast") else 0.] * 40, floor)
                           for key, (_, _, floor) in SIGNALS.items()}}


def fixture_events(n, *, shift=True):
    boxes = [[0, i * 10, 0, i * 10 + 5, 5] for i in range(5)]
    events = []
    for sequence in range(1, n + 1):
        changes = shift and 12 < sequence <= 48
        predictions = [] if changes else [{"class_id": 0, "xyxy": boxes[0][1:], "confidence": .7}]
        when = TIME + timedelta(seconds=sequence)
        released = when + timedelta(seconds=3.01)
        row = {**MODEL, "encoder": ENCODER, "embedding": [1., 0.],
               "visual": {"brightness": .12 if changes else .5, "contrast": .10 if changes else .5},
               "logical_seconds": sequence, "predictions": predictions,
               "signals": {"present": bool(predictions), "class_counts": [len(predictions), 0, 0, 0],
                           "confidence": [p["confidence"] for p in predictions]}}
        performance = {**score_predictions(predictions, boxes), "by_class": class_audit(predictions, boxes)}
        events.append({"sequence": sequence, "processed_at": when.isoformat(), "observation": row,
                       "label_release_sequence": sequence + 3, "released_at": released.isoformat(),
                       "performance": performance})
    return events, boxes


def analyze(rows, session_id=SID):
    return analyze_revision(rows, fixture_reference(), session_id=session_id, settings=DEFAULT, policy="PageHinkley")


def test_attainable_performance_and_stable_control_with_delays():
    events, _ = fixture_events(86)
    result = analyze(events)
    episodes = [e for e in result["episodes"] if e["category"] == "performance"]
    assert len(episodes) == 1
    assert episodes[0]["sequence"] == 40 and episodes[0]["state"] == "RESOLVED"
    assert episodes[0]["impact"]["reference_expected_recall"] == pytest.approx(.2)
    assert episodes[0]["impact"]["loss_lower_bound"] > 0
    assert episodes[0]["impact"]["comparable_defects"] == 60
    assert not [e for e in analyze(fixture_events(86, shift=False)[0])["episodes"] if e["category"] == "performance"]
    for frame in result["timeline"]:
        seq = frame["sequence"]
        assert frame["released_sources"] == ([seq - 4] if seq >= 5 else [])
    changed = deepcopy(events)
    for event in changed[30:]:
        event["performance"] = {"tp": 0, "fp": 0, "fn": 0, "by_class": []}
    assert analyze(changed)["timeline"][:34] == result["timeline"][:34]


def test_class_adjustment_and_minimum_support():
    baseline = fixture_reference()["class_performance"]
    positive = {"tp": 1, "fp": 0, "fn": 4,
                "by_class": [{"tp": 1, "fn": 4}] + [{"tp": 0, "fn": 0}] * 3}
    assert performance_block([positive] * 11, baseline)["status"] == "INSUFFICIENT_EVIDENCE"
    block = performance_block([positive] * 12, baseline)
    assert block["comparable_recall"] == pytest.approx(.2)
    assert block["reference_expected_recall"] == pytest.approx(.2)
    assert block["status"] == "NO_DETERIORATION_DETECTED"
    unsupported = {**positive, "by_class": list(reversed(positive["by_class"]))}
    assert performance_block([unsupported] * 12, baseline)["status"] == "INSUFFICIENT_EVIDENCE"


def test_non_overlapping_prediction_support_and_deployment_isolation():
    rows, _ = fixture_events(38, shift=False)
    result = analyze(rows)
    for step in result["timeline"]:
        assert (step["signals"]["class_distance"] is not None) == (step["sequence"] % 12 == 0)
    for row in rows[24:]:
        row["observation"] = {**row["observation"], "deployment_generation": 2}
    after = analyze(rows)
    assert after["timeline"][24]["states"]["LabelAudit:performance"] == "UNAVAILABLE"
    assert not any(step["released_sources"] for step in after["timeline"][24:])
    assert analyze(rows) == after
    other = analyze(rows, "independent")
    assert other["session_id"] == "independent"
    assert other["timeline"] == after["timeline"]
    assert not analyze(fixture_events(12, shift=False)[0], "separate")["episodes"]
    with pytest.raises(ValueError, match="contiguous"):
        analyze([rows[0], *rows])


def test_adapter_parity_uses_full_persisted_objects(tmp_path, monkeypatch):
    engine = create_engine(f"sqlite:///{tmp_path / 'parity.db'}")
    Base.metadata.create_all(engine)
    factory = sessionmaker(engine, expire_on_commit=False)
    monkeypatch.setattr(drift_api, "Session", factory)
    approved = frozen_policy()
    monkeypatch.setattr(drift_api, "frozen_policy", lambda: {
        **approved, "reference_digest": digest(fixture_reference()),
        "manifest_sha256": fixture_reference()["manifest_sha256"],
    })
    monkeypatch.setattr(drift_api, "revised_reference_fit", lambda db, key: fixture_reference())
    events, boxes = fixture_events(86)
    plan = [{"sample": f"frame-{i}"} for i in range(len(events))]
    monkeypatch.setattr(drift_api, "development_manifest", lambda manifest: (
        None, manifest, [{"id": entry["sample"], "boxes": boxes} for entry in plan]
    ))
    with factory.begin() as db:
        db.add(ReplaySession(id=SID, status="paused", position=43, plan=plan, history=[], reference_id="ref",
                             config={"manifest_sha256": "verified-development"}))
    client = TestClient(app)
    url = f"/api/v1/drift/sessions/{SID}/refresh"
    policy_response = client.get("/api/v1/drift/policy").json()
    assert policy_response["policy"] == "PageHinkley"
    assert policy_response["comparators"] == ["ADWIN"]
    assert policy_response["label_audit_operational"]
    case = {"scenario": "brightness_abrupt", "seed": 29, "fps": 1, "count": len(events), "onset": 13,
            "expected_family": "visual", "last_detection_sequence": len(events), "events": events}
    for start, end in ((0, 43), (43, len(events))):
        with factory.begin() as db:
            db.get(ReplaySession, SID).position = end
            for e in events[start:end]:
                db.add(ReplayEvent(session_id=SID, sequence=e["sequence"],
                                   processed_at=datetime.fromisoformat(e["processed_at"]),
                                   released_at=datetime.fromisoformat(e["released_at"]),
                                   release_sequence=e["label_release_sequence"], observation=e["observation"],
                                   performance={k: v for k, v in e["performance"].items() if k != "by_class"}))
        expected = revised_case({**case, "events": events[:end]}, fixture_reference(), approved["settings"],
                                "PageHinkley", session_id=SID)["decisions"]
        response = client.post(url)
        assert response.status_code == 200, response.text
        observed = response.json()
        assert observed["policy_id"] == approved["id"]
        assert observed["policy_status"] == "approved"
        assert observed["settings"] == {"ADWIN": "responsive", "PageHinkley": "guarded"}
        assert {k: observed[k] for k in expected if k != "episodes"} == {k: v for k, v in expected.items()
                                                                         if k != "episodes"}
        # SQLite drops timezone information during round-trip.
        for episode in observed["episodes"]:
            episode["timestamp"] = datetime.fromisoformat(episode["timestamp"]).replace(tzinfo=timezone.utc).isoformat()
        assert observed["episodes"] == expected["episodes"]
        assert any(e["category"] == "visual" for e in expected["episodes"])
        performance = next(e for e in expected["episodes"] if e["category"] == "performance")
        assert performance["operational"] and performance["algorithm"] == "LabelAudit"
        assert performance["state"] == ("DRIFT_CONFIRMED" if end == 43 else "RESOLVED")
        assert client.post(url).json() == response.json()


def test_bounded_numerical_sweep_reproduces_and_positive_controls_detect():
    records = numerical()
    assert len(records) == 112
    assert records == numerical()
    _, summary = numeric_settings(records)
    assert all(any(row["detected"] for row in values.values()) for values in summary.values())
    for algorithm in summary:
        for direction in ("positive", "negative", "gradual"):
            assert any(r["delay_frames"] is not None for r in records if r["algorithm"] == algorithm
                       and r["scenario"] == direction and r["length"] == 64 and r["effect"] == .25)



def test_inactive_detector_cannot_qualify_and_no_qualified_policy_is_explicit():
    score = {"ADWIN": {"hits": [], "false_episodes": 0},
             "PageHinkley": {"hits": [{"delay_frames": 7}], "false_episodes": 1}}
    assert select_operational(score) == "PageHinkley"
    score["PageHinkley"]["hits"].clear()
    assert select_operational(score) is None
    config = drift_api.config_for(fixture_reference())
    assert config["policy"] is None and config["policy_status"] == "insufficient_evidence"
    events, _ = fixture_events(43)
    report = drift_api.analyze_snapshot(events, config, SID)
    assert all(not e["operational"] for e in report["episodes"] if e["category"] != "performance")
    audit = next(e for e in report["episodes"] if e["category"] == "performance")
    assert audit["operational"] and audit["state"] == "DRIFT_CONFIRMED"


def test_policy_qualification_requires_a_paired_control_and_expected_signal():
    stable = {"seed": 17, "onset": None, "plan": [{"sample": "one"}],
              "results": {"PageHinkley": {"stable_false_episodes": 0}}, "decisions": {"episodes": []}}
    shift = {**stable, "scenario": "contrast", "onset": 13, "last_detection_sequence": 36,
             "expected_family": "visual",
             "decisions": {"episodes": [{"algorithm": "PageHinkley", "category": "visual",
                                         "sequence": 24, "evidence": [{"signal": "brightness"}]}]}}
    assert select_operational(qualification_evidence([stable, shift], ["PageHinkley"])) is None
    shift["decisions"]["episodes"][0]["evidence"][0]["signal"] = "contrast"
    assert select_operational(qualification_evidence([shift], ["PageHinkley"])) is None
    assert select_operational(qualification_evidence([stable, shift], ["PageHinkley"])) == "PageHinkley"
