"""Frozen P8 evaluator. Protected paths exist only in the offline worker command."""
import argparse
import csv
import io
import json
import time
from collections import Counter
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from pathlib import Path

import numpy as np
from PIL import Image

from .adaptation_api import ANCHORS, adaptation_data
from .adaptation_evidence import project
from .adaptation_policy import PolicyConfig, capacity, decide, estimate, spend
from .db import EVALUATION_ROOT, Session
from .drift_api import analyze_snapshot, config_for, revised_reference_fit
from .drift_experiment import match
from .drift_performance import class_audit
from .drift_policy import POLICY_PATH
from .model_store import MODEL_ROOT, Deployment
from .replay_logic import ReplayConfig, plan_stream, prediction_signals, score_predictions, transform
from .research_validation import counts, predictions, summarize
from .training_data import DATASET_ID, json_bytes, sha, validate_paths
from .visual_encoder import scalar_visual, visual_features
from .yolo_pipeline import load_detector, percentile, setup_runtime

FROZEN = Path(__file__).with_name("p8_protocol.json")
FROZEN_SHA256 = "6ae305b879a3bcd788a7ca178a7cdaaa2db0211c1c031d7c4ed6d0b5419164d8"
ARMS = ("static", "periodic_fine_tuning", "cost_aware")
EPOCH = datetime(2000, 1, 1, tzinfo=timezone.utc)


def cohort(root, name, protocol, *, decisions_complete=False):
    if name not in {"final_replay", "final_score"} or (name == "final_score" and not decisions_complete):
        raise ValueError("Final scoring is available only after the decision ledger is frozen")
    path = root / f"{name}.json"
    pin = protocol["manifests"][name]
    if sha(path) != pin["sha256"]:
        raise ValueError(f"Frozen {name} manifest does not match")
    rows = json.loads(path.read_bytes())
    if (len(rows) != pin["images"] or len({r["id"] for r in rows}) != len(rows)
            or any(r["partition"] != name for r in rows)):
        raise ValueError("Unexpected protected cohort")
    validate_paths(rows, name)
    return rows


def pixels_for(root, partition, row, entry):
    image_root = (root / "images" / partition).resolve()
    path = (root / row["image"]).resolve()
    if not path.is_relative_to(image_root):
        raise ValueError("Protected input path escaped its partition")
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != row["file_sha256"]:
        raise ValueError("Protected image differs from the frozen manifest")
    with Image.open(io.BytesIO(raw)) as original:
        image = original.convert("RGB")
    if image.size != (row["width"], row["height"]):
        raise ValueError("Protected input image dimensions differ")
    return transform(image, entry)


def operating_stats(records):
    totals = {key: sum(block[key] for record in records for block in record["operating"])
              for key in ("tp", "fp", "fn")}
    return {**totals, "precision": totals["tp"] / (totals["tp"] + totals["fp"])
            if totals["tp"] + totals["fp"] else None,
            "recall": totals["tp"] / (totals["tp"] + totals["fn"]) if totals["tp"] + totals["fn"] else None}


def accuracy(records):
    return {**summarize(records), "images": len(records), "operating": operating_stats(records)}


def stamp(sequence, fps):
    return (EPOCH + timedelta(seconds=(sequence - 1) / fps)).isoformat()


def replay(root, rows, model, protocol, scenario, cached):
    cpu, parent = protocol["cpu"], protocol["incumbent"]
    config = ReplayConfig(scenario=scenario, seed=protocol["seed"], count=len(rows), fps=protocol["fps"],
                          onset=protocol["onset"], factor=protocol["brightness_factor"],
                          duration=protocol["ramp_frames"], label_delay=protocol["label_delay"])
    plan = plan_stream(rows, config)
    by_id = {r["id"]: r for r in rows}
    events, audits, scores = [], {}, []
    for entry in plan:
        seq = entry["sequence"]
        row = by_id[entry["sample"]]
        key = (row["id"], entry["factor"])
        if key not in cached:
            pixels = pixels_for(root, "final_replay", row, entry)
            start = time.perf_counter()
            raw = predictions(model, pixels, cpu, cpu["map_confidence"])
            elapsed = (time.perf_counter() - start) * 1000
            boxes = [{"class_id": int(c), "xyxy": box.tolist(), "confidence": float(p)}
                     for box, c, p in zip(*raw) if p >= cpu["operating_confidence"]]
            embedding, encoder, _ = visual_features(pixels)
            cached[key] = ({"model_id": parent["id"], "model_version": parent["version"],
                            "deployment_generation": parent["generation"], "imgsz": cpu["imgsz"],
                            "encoder": encoder, "embedding": embedding, "visual": scalar_visual(pixels),
                            "signals": prediction_signals(boxes) | {"inference_ms": elapsed},
                            "predictions": boxes}, elapsed, raw)
        observation, _, raw = cached[key]
        release = seq + config.label_delay
        performance = None
        if release <= len(rows):
            labels = row["boxes"]
            predicted = observation["predictions"]
            performance = score_predictions(predicted, labels) | {"by_class": class_audit(predicted, labels)}
            audits[seq] = {"id": row["id"], "group": row["group"]}
            scores.append((seq, counts(row, *raw, cpu)))
        events.append({"sequence": seq, "processed_at": stamp(seq, config.fps),
                       "label_release_sequence": release,
                       "released_at": stamp(release, config.fps) if performance is not None else None,
                       "performance": performance,
                       "observation": observation | {"logical_seconds": entry["logical_seconds"]}})
    return plan, events, audits, scores


def periodic_attempts(protocol, ledger, frames):
    preset = protocol["periodic_workload"]
    anchor = preset["anchor_t4_s"] + preset["anchor_validation_cpu_s"]
    rows = []
    for frontier in protocol["periodic_frames"]:
        remaining = (frames - frontier) / protocol["fps"]
        if ledger["images"] < preset["adaptation_images"]:
            reason = "Insufficient common released training inventory"
        elif remaining < anchor:
            reason = "Measured matching workload cannot finish before the replay horizon"
        else:
            raise ValueError("Frozen non-execution design requires reapproval for a feasible intervention")
        rows.append({"frontier": frontier, "action": "SCHEDULED_FINE_TUNE", "state": "blocked",
                     "reason": reason, "remaining_logical_s": remaining, "reference_workload_s": anchor})
    return rows


def evaluate_scenario(root, rows, model, protocol, config, ledger, name, cached):
    plan, events, audits, scores = replay(root, rows, model, protocol, name, cached)
    onset = None if name == "stable" else protocol["onset"]
    fps = protocol["fps"]
    case = {"onset": onset, "expected_family": "visual", "fps": fps, "count": len(rows),
            "last_detection_sequence": len(rows)}
    report = analyze_snapshot(events, config, name)
    detectors = {algo: match(report, case, algo) for algo in ("ADWIN", "PageHinkley")}
    rules = PolicyConfig(**protocol["caps"])
    common_budget = capacity(rules, spend(labels=ledger["images"]))
    decisions = []
    for frontier in protocol["decision_frames"]:
        now = analyze_snapshot(events[:frontier], config, name)
        now["policy_id"] = config["policy_id"]
        eligible = {seq: item for seq, item in audits.items() if seq + protocol["label_delay"] <= frontier}
        model_at_frontier = events[frontier - 1]["observation"]
        evidence = project(now, model_at_frontier, frontier, eligible, config["reference"]["class_performance"])
        decision = decide(evidence | {"adaptation": ledger, "history": dict.fromkeys(
            ("failed_fine_tune", "cooldown", "duplicate", "pending"), False)}, rules, common_budget, ANCHORS)
        if decision["selected_action"] in {"FINE_TUNE", "FULL_RETRAIN", "RECALIBRATE_CONFIDENCE"}:
            raise ValueError("Frozen P8 design cannot silently skip an eligible weight or threshold intervention")
        decisions.append({"frontier": frontier, "released_audit_labels": len(eligible),
                          "episode_ids": [e["id"] for e in evidence["episodes"]], **decision})
    arm_rows = {
        "static": [],
        "periodic_fine_tuning": periodic_attempts(protocol, ledger, len(rows)),
        "cost_aware": decisions,
    }
    stage = {label: accuracy([value for seq, value in scores if condition(seq)]) for label, condition in (
        ("prefix", lambda seq: seq < protocol["onset"]), ("suffix", lambda seq: seq >= protocol["onset"]))}
    distinct = sorted({r["group"] for r in rows})
    return {"plan": plan, "groups": distinct, "released_audit_images": len(audits),
            "detectors": detectors, "episodes": report["episodes"], "alarms": report["alarms"],
            "audit_replay_metrics": stage, "strategies": {
                arm: {"decisions": arm_rows[arm], "executed_interventions": 0, "accepted_candidates": 0,
                      "rejected_candidates": 0, "new_training_labels": 0,
                      "adaptation_resource_use": spend(), "recovery": None,
                      "training_labels_available": ledger["images"],
                      "collect_requests": sum(r.get("selected_action") == "COLLECT_LABELS" for r in arm_rows[arm])}
                for arm in ARMS}}


def final_scoring(root, protocol, model, replay_rows, *, decisions_complete):
    rows = cohort(root, "final_score", protocol, decisions_complete=decisions_complete)
    for key in ("id", "group", "file_sha256", "decoded_sha256"):
        if {r[key] for r in rows} & {r[key] for r in replay_rows}:
            raise ValueError(f"Final replay and final scoring overlap by {key}")
    output = {}
    for name, factor in zip(protocol["scoring_slices"], (1., protocol["brightness_factor"])):
        records, elapsed = [], []
        for row in rows:
            pixels = pixels_for(root, "final_score", row, {"transform": "brightness", "factor": factor})
            start = time.perf_counter()
            raw = predictions(model, pixels, protocol["cpu"], protocol["cpu"]["map_confidence"])
            elapsed.append((time.perf_counter() - start) * 1000)
            records.append(counts(row, *raw, protocol["cpu"]))
        output[name] = accuracy(records) | {"groups": len({r["group"] for r in rows}),
                                            "predict_ms": {"p50": percentile(elapsed, .5),
                                                           "p95": percentile(elapsed, .95)}}
    return output


def detector_summary(replays):
    output = {}
    for algorithm in ("ADWIN", "PageHinkley"):
        rows = [case["detectors"][algorithm] for case in replays.values()]
        expected = sum(row["expected_event"] for row in rows)
        detected = sum(row["matched"] for row in rows)
        stable = sum(row["stable_frames"] for row in rows)
        false = sum(row["stable_false_episodes"] for row in rows)
        output[algorithm] = {
            "detected": detected, "expected": expected, "missed": expected - detected,
            "detection_rate": detected / expected if expected else None,
            "delays_frames": [row["delay_frames"] for row in rows if row["matched"]],
            "delays_logical_seconds": [row["delay_logical_seconds"] for row in rows if row["matched"]],
            "stable_frames": stable, "stable_false_episodes": false,
            "false_episodes_per_1000_stable_frames": 1000 * false / stable if stable else None,
            "stable_raw_alarms": sum(row["stable_raw_alarms"] for row in rows),
            "other_episodes": sum(row["other_episodes"] for row in rows),
        }
    return output


def export(output, report):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    (output / "comparison.json").write_bytes(json_bytes(report))
    with (output / "comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("arm", "slice", "precision_at_025", "recall_at_025", "map50", "map50_95",
                         "executed_interventions", "training_gpu_minutes", "validation_cpu_minutes"))
        for arm in ARMS:
            for key, score in report["final_scoring"].items():
                writer.writerow((arm, key, score["operating"]["precision"], score["operating"]["recall"],
                                 score["overall"]["map50"], score["overall"]["map50_95"], 0, 0, 0))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    final = report["final_scoring"]
    x = np.arange(len(final))
    axes[0].bar(x - .17, [r["overall"]["map50"] for r in final.values()], .34, label="mAP@50")
    axes[0].bar(x + .17, [r["overall"]["map50_95"] for r in final.values()], .34, label="mAP@50:95")
    axes[0].set_xticks(x, list(final))
    axes[0].set_title("Final accuracy shared by the three arms")
    axes[0].legend()
    for offset, algorithm in ((-.17, "ADWIN"), (.17, "PageHinkley")):
        result = [r["detectors"][algorithm] for r in report["replay"].values()]
        axes[1].bar(np.arange(2) + offset, [sum(r["matched"] for r in result),
                    sum(r["stable_false_episodes"] for r in result)], .34, label=algorithm)
    axes[1].set_xticks([0, 1], ["Matched shifts", "Stable false alerts"])
    axes[1].set_title("Frozen detectors")
    axes[1].legend()
    fig.savefig(output / "comparison.png", dpi=150)
    plt.close(fig)


def run(output):
    if sha(FROZEN) != FROZEN_SHA256:
        raise ValueError("Frozen protocol digest differs")
    protocol = json.loads(FROZEN.read_bytes())
    if protocol["dataset_id"] != DATASET_ID or sha(POLICY_PATH) != protocol["detector"]["sha256"]:
        raise ValueError("Frozen dataset or detector evidence differs")
    parent = protocol["incumbent"]
    checkpoint = MODEL_ROOT / "jobs" / parent["id"] / "result/best.pt"
    if sha(checkpoint) != parent["sha256"]:
        raise ValueError("Frozen incumbent checkpoint differs")
    with Session() as db:
        live = db.get(Deployment, 1)
        if not live or (live.run_id, live.generation) != (parent["id"], parent["generation"]):
            raise ValueError("Live deployment has changed")
        config = config_for(revised_reference_fit(db, protocol["detector"]["reference"]))
        ledger = adaptation_data(db, datetime.fromisoformat(protocol["training_label_cutoff"]))
    if config["policy_id"] != "p4-operational-v1" or ledger["images"] != protocol["training_label_count"]:
        raise ValueError("Frozen monitoring configuration or as-of label ledger differs")
    full = estimate("FULL_RETRAIN", PolicyConfig(**protocol["caps"]), ledger["images"], ANCHORS)
    output.mkdir(parents=True, exist_ok=False)
    (output / "protocol.json").write_bytes(FROZEN.read_bytes())
    root = EVALUATION_ROOT / DATASET_ID
    runtime = setup_runtime("cpu", protocol["cpu"]["threads"])
    start = time.perf_counter()
    model = load_detector(checkpoint)
    replay_rows = cohort(root, "final_replay", protocol)
    cached = {}
    results = {name: evaluate_scenario(root, replay_rows, model, protocol, config, ledger, name, cached)
               for name in protocol["scenarios"]}
    strategy_ledger = {"protocol_sha256": FROZEN_SHA256, "arm_caps": protocol["caps"],
                       "full_retraining_estimate": full, "training_inventory": ledger["released_samples"],
                       "common_audit_images_per_scenario": len(replay_rows) - protocol["label_delay"],
                       "replay": results}
    decision_path = output / "decisions.json"
    decision_path.write_bytes(json_bytes(strategy_ledger))
    replay_seconds = time.perf_counter() - start
    start = time.perf_counter()
    score = final_scoring(root, protocol, model, replay_rows, decisions_complete=decision_path.is_file())
    report = {**strategy_ledger, "decision_ledger_sha256": sha(decision_path), "final_scoring": score,
              "runtime": runtime, "shared_evaluation_wall_s": {
                  "replay": replay_seconds, "final_scoring": time.perf_counter() - start},
              "unique_replay_predictions": len(cached),
              "research_v3_included": False, "detector_summary": detector_summary(results),
              "policy_actions": dict(Counter(d["selected_action"] for case in results.values()
                                             for d in case["strategies"]["cost_aware"]["decisions"]))}
    export(output, report)
    print(json_bytes({key: report[key] for key in ("policy_actions", "shared_evaluation_wall_s",
                                                  "unique_replay_predictions", "detector_summary")}).decode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
