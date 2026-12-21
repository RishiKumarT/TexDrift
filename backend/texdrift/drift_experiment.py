"""Reproducible group-disjoint development calibration and assessment."""
import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from .db import Session
from .drift_api import reference_fit
from .drift_engine import ALGORITHMS, PROFILES, SIGNALS, analyze, digest
from .drift_performance import class_audit
from .model_store import MODEL_ROOT
from .replay_jobs import frame_observation
from .replay_logic import ReplayConfig, development_cohorts, plan_stream, score_predictions
from .replay_store import development_manifest
from .training_data import json_bytes

SCENARIOS = {
    "stable": None, "brightness_abrupt": "visual", "brightness_gradual": "visual",
    "contrast": "visual", "class_mix": "prediction", "fabric_appearance": "visual",
}


def match(report, case, algorithm):
    episodes = [event for event in report["episodes"] if event["algorithm"] == algorithm]
    onset, category = case["onset"], case["expected_family"]
    expected = [e for e in episodes if e["category"] == category and onset is not None
                and onset <= e["sequence"] <= case["last_detection_sequence"]]
    stable_episodes = [e for e in episodes if onset is None or e["sequence"] < onset]
    first = expected[0] if expected else None
    return {"matched": bool(first), "expected_event": onset is not None,
            "delay_frames": first["sequence"] - onset if first else None,
            "delay_logical_seconds": (first["sequence"] - onset) / case["fps"] if first else None,
            "stable_false_episodes": len(stable_episodes),
            "stable_raw_alarms": sum(a["algorithm"] == algorithm and (onset is None or a["sequence"] < onset)
                                     for a in report["alarms"]),
            "stable_frames": onset - 1 if onset else case["count"],
            "repeated_matches": max(0, len(expected) - 1),
            "other_episodes": len(episodes) - len(stable_episodes) - len(expected),
            "raw_alarms": sum(a["algorithm"] == algorithm for a in report["alarms"])}


def generate(root, cohort, scenario, count, seed, cache, *, onset=13, audit_classes=False):
    config = ReplayConfig(count=count, scenario=scenario, onset=onset, duration=8, seed=seed,
                          fps=1.5, factor=.55, target_class=0, target_fraction=.5, label_delay=3)
    order = plan_stream(cohort, config)
    labels = {r["id"]: r["boxes"] for r in cohort}
    groups = {r["id"]: r["group"] for r in cohort}
    clock = datetime(2000, 1, 1, tzinfo=timezone.utc)
    events = []
    for entry in order:
        key = (entry["sample"], entry["transform"], entry["factor"])
        if key not in cache:
            cache[key] = frame_observation(root, entry, None)
        row = {**cache[key], "logical_seconds": entry["logical_seconds"]}
        seq = entry["sequence"]
        release = seq + config.label_delay
        audit = None
        if release <= count:
            audit = score_predictions(row["predictions"], labels[entry["sample"]])
            if audit_classes:
                audit["by_class"] = class_audit(row["predictions"], labels[entry["sample"]])
        events.append({"sequence": seq, "processed_at": (clock + timedelta(seconds=entry["logical_seconds"])).isoformat(),
                       "label_release_sequence": release,
                       "released_at": (clock + timedelta(seconds=(release - 1) / config.fps + .001)).isoformat()
                       if release <= count else None,
                       "performance": audit, "observation": row})
    return {"scenario": scenario, "onset": None if scenario == "stable" else config.onset,
            "expected_family": SCENARIOS[scenario], "last_detection_sequence": count,
            "seed": seed, "fps": config.fps, "count": count, "configuration": config.model_dump(),
            "plan": order, "groups": sorted({groups[e["sample"]] for e in order}), "events": events}


def evaluate_case(case, reference, profile, policy):
    import time

    started = time.perf_counter()
    report = analyze(case["events"], reference, session_id=case["scenario"] + "-" + str(case["seed"]),
                     profile=profile, policy=policy)
    elapsed = (time.perf_counter() - started) * 1000
    return {**{k: v for k, v in case.items() if k != "events"},
            "results": {a: match(report, case, a) for a in ALGORITHMS},
            "analysis_ms": elapsed, "decisions": report}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", default="2b0d2f14-fc48-48ae-aa01-088dd7f310cc")
    parser.add_argument("--output", type=Path, default=MODEL_ROOT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if any((args.output / name).exists() for name in ("drift-calibration.json", "drift-experiment.json")):
        parser.error("Choose a fresh output directory; previous experiments are immutable")
    with Session() as db:
        reference = reference_fit(db, args.reference)
    reference_digest = digest(reference)
    root, manifest, rows = development_manifest(reference["manifest_sha256"])
    _, holdout = development_cohorts(rows)
    groups = sorted({r["group"] for r in holdout})
    calibration_groups = set(groups[::2])
    calibration_rows = [r for r in holdout if r["group"] in calibration_groups]
    assessment_rows = [r for r in holdout if r["group"] not in calibration_groups]
    cache = {}
    calibration_cases = [generate(root, calibration_rows, scenario, 24, 42, cache)
                         for scenario in ("stable", "brightness_abrupt")]
    warm = evaluate_case(calibration_cases[0], reference, "conservative", "PageHinkley")
    for key, (_, minimum) in SIGNALS.items():
        stable_effects = [abs(m["effect"]) for step in warm["decisions"]["timeline"]
                          for name, checks in step["evidence"].items() if name.startswith("PageHinkley:")
                          for m in checks if m["signal"] == key]
        floor = float(np.clip(np.quantile(stable_effects, .9), minimum, 2 * minimum)) if stable_effects else minimum
        reference["parameters"][key]["floor"] = floor

    trials = []
    for profile in PROFILES:
        empirical = [evaluate_case(case, reference, profile, "PageHinkley") for case in calibration_cases]
        for algorithm in ALGORITHMS:
            stable, shifted = [case["results"][algorithm] for case in empirical]
            trials.append({"profile": profile, "algorithm": algorithm, "stable": stable, "shift": shifted})
    selected = min(trials, key=lambda row: (
        row["stable"]["stable_false_episodes"] + row["shift"]["stable_false_episodes"],
        not row["shift"]["matched"], row["shift"]["delay_frames"] if row["shift"]["matched"] else 999,
        row["profile"] != "conservative", row["algorithm"] != "PageHinkley",
    ))
    calibration = {"reference_digest": reference_digest, "profile": selected["profile"],
                   "policy": selected["algorithm"], "manifest_sha256": manifest,
                   "floors": {key: value["floor"] for key, value in reference["parameters"].items()},
                   "groups": sorted(calibration_groups), "seed": 42, "trials": trials,
                   "criterion": "fewest pre-onset/stable false episodes, then brightness match and delay",
                   "assessment_seeds": [17, 29]}
    evaluated = []
    for seed in calibration["assessment_seeds"]:
        for scenario in SCENARIOS:
            case = generate(root, assessment_rows, scenario, 36, seed, cache)
            evaluated.append(evaluate_case(case, reference, calibration["profile"], calibration["policy"]))
    summary = {}
    for algorithm in ALGORITHMS:
        results = [case["results"][algorithm] for case in evaluated]
        stable_frames = sum(r["stable_frames"] for r in results)
        false = sum(r["stable_false_episodes"] for r in results)
        expected = sum(r["expected_event"] for r in results)
        detected = sum(r["matched"] for r in results)
        summary[algorithm] = {
            "detected": detected, "expected": expected, "missed": expected - detected,
            "detection_rate": detected / expected if expected else None,
            "stable_frames": stable_frames, "false_episodes": false,
            "false_episodes_per_1000": 1000 * false / stable_frames if stable_frames else None,
            "false_raw_alarms": sum(r["stable_raw_alarms"] for r in results),
            "repeated_matches": sum(r["repeated_matches"] for r in results),
            "other_episodes": sum(r["other_episodes"] for r in results),
            "delays_frames": [r["delay_frames"] for r in results if r["matched"]],
        }
    timings = [case["analysis_ms"] for case in evaluated]
    summary.update({
        "analysis_ms_p50_p95": np.quantile(timings, [.5, .95]).tolist() if timings else None,
        "agreement": sum(c["results"]["ADWIN"]["matched"] == c["results"]["PageHinkley"]["matched"]
                         for c in evaluated if c["expected_family"] is not None),
        "assessed_shift_traces": sum(c["expected_family"] is not None for c in evaluated),
        "unique_genuine_inference_inputs": len(cache),
        "assessment_groups": sorted(set(groups) - calibration_groups),
    })
    report = {"calibration": calibration, "assessment": evaluated, "summary": summary}
    (args.output / "drift-calibration.json").write_bytes(json_bytes(calibration))
    (args.output / "drift-experiment.json").write_bytes(json_bytes(report))
    print(json_bytes(summary).decode())


if __name__ == "__main__":
    main()

