"""Predeclared, versioned development-only P4 comparison."""
import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

from .db import Session
from .drift_api import reference_fit, revised_reference_fit
from .drift_engine import ALGORITHMS, digest
from .drift_experiment import SCENARIOS, evaluate_case, generate, match
from .drift_policy import qualification_evidence, select_operational
from .drift_revision import OPTIONS, REVISION, analyze_revision, make_detector
from .model_store import MODEL_ROOT
from .replay_logic import development_cohorts
from .replay_store import development_manifest
from .training_data import json_bytes, sha


def numerical():
    result = []
    for algorithm, settings in OPTIONS.items():
        for setting in settings:
            for seed in (1701, 2901):
                for length in (32, 64):
                    noise = np.random.default_rng(seed).normal(0, .05, 2 * length)
                    for i in range(1, len(noise)):
                        noise[i] += .5 * noise[i - 1]
                    for kind, effect in [("stable", 0.)] + [
                        (kind, effect) for kind in ("positive", "negative", "gradual") for effect in (.10, .25)
                    ]:
                        shift = np.zeros(2 * length)
                        if kind != "stable":
                            shift[length:] = (-effect if kind == "negative" else effect)
                        if kind == "gradual":
                            shift[length:length + 16] = np.linspace(effect / 16, effect, 16)
                        detector = make_detector(algorithm, setting)
                        alarms = []
                        for index, value in enumerate(np.clip(.5 + noise + shift, 0, 1), 1):
                            detector.update(value)
                            if detector.drift_detected:
                                alarms.append(index)
                        first = next((index for index in alarms if index > length), None) if effect else None
                        result.append({"algorithm": algorithm, "setting": setting, "seed": seed, "length": length,
                                       "scenario": kind, "effect": effect, "alarms": alarms,
                                       "false_raw_alarms": sum(not effect or i <= length for i in alarms),
                                       "delay_frames": first - length - 1 if first else None})
    return result


def numeric_settings(records):
    selection, summaries = {}, {}
    for algorithm in OPTIONS:
        rows = {}
        for setting in OPTIONS[algorithm]:
            group = [r for r in records if r["algorithm"] == algorithm and r["setting"] == setting]
            delays = [r["delay_frames"] for r in group if r["delay_frames"] is not None]
            expected = sum(r["scenario"] != "stable" for r in group)
            rows[setting] = {"false_raw_alarms": sum(r["false_raw_alarms"] for r in group),
                             "detected": len(delays), "missed": expected - len(delays),
                             "median_delay": float(np.median(delays)) if delays else None}
        selection[algorithm] = min(rows, key=lambda s: (
            rows[s]["false_raw_alarms"], rows[s]["missed"],
            rows[s]["median_delay"] if rows[s]["median_delay"] is not None else 999, s != "guarded"
        ))
        summaries[algorithm] = rows
    return selection, summaries


def revised_case(case, reference, settings, policy, *, session_id=None):
    started = time.perf_counter()
    session_id = session_id or case["scenario"] + "-" + str(case["seed"])
    report = analyze_revision(case["events"], reference, session_id=session_id,
                              settings=settings, policy=policy)
    elapsed = (time.perf_counter() - started) * 1000
    results = {}
    for algorithm in ALGORITHMS:
        selected = [a for a in report["alarms"] if a["algorithm"] == algorithm]
        checks = [item for tick in report["timeline"] for key, values in tick["evidence"].items()
                  if key.startswith(algorithm + ":") for item in values]
        results[algorithm] = {**match(report, case, algorithm),
                              "alarm_first_stages": dict(Counter(a["first_stage"] for a in selected)),
                              "alarm_final_stages": dict(Counter(a["disposition"] for a in selected)),
                              "check_stages": dict(Counter(check["stage"] for check in checks))}
    audit = [block for tick in report["timeline"] for block in tick["completed_audits"]]
    return {**{k: v for k, v in case.items() if k != "events"}, "results": results,
            "analysis_ms": elapsed, "decisions": report,
            "labelled_performance": {"blocks": dict(Counter(b["status"] for b in audit)),
                                     "stages": dict(Counter(b["stage"] for b in audit)),
                                     "episodes": sum(e["category"] == "performance" for e in report["episodes"]),
                                     "eligible_labels": sum(len(t["released_sources"]) for t in report["timeline"])}}


def summarize(cases, policy=None):
    totals = {}
    for key in (*ALGORITHMS, "operational"):
        if key == "operational" and policy is None:
            continue
        results = [c["results"][policy if key == "operational" else key] for c in cases]
        stages, final_stages, checks = Counter(), Counter(), Counter()
        for item in results:
            stages.update(item.get("alarm_first_stages", {}))
            final_stages.update(item.get("alarm_final_stages", {}))
            checks.update(item.get("check_stages", {}))
        expected = sum(r["expected_event"] for r in results)
        detected = sum(r["matched"] for r in results)
        false = sum(r["stable_false_episodes"] for r in results)
        stable = sum(r["stable_frames"] for r in results)
        totals[key] = {"detected": detected, "expected": expected, "missed": expected - detected,
                       "raw_alarms": sum(r["raw_alarms"] for r in results),
                       "false_raw_alarms": sum(r["stable_raw_alarms"] for r in results),
                       "false_episodes": false, "stable_frames": stable,
                       "false_episodes_per_1000": 1000 * false / stable if stable else None,
                       "other_episodes": sum(r["other_episodes"] for r in results),
                       "repeated_matches": sum(r["repeated_matches"] for r in results),
                       "delays_frames": [r["delay_frames"] for r in results if r["matched"]],
                       "alarm_first_stages": dict(stages), "alarm_final_stages": dict(final_stages), "check_stages": dict(checks)}
    labels, label_stages = Counter(), Counter()
    for case in cases:
        labels.update(case.get("labelled_performance", {}).get("blocks", {}))
        label_stages.update(case.get("labelled_performance", {}).get("stages", {}))
    totals["labelled_performance"] = {"blocks": dict(labels), "stages": dict(label_stages), "episodes": sum(
        c.get("labelled_performance", {}).get("episodes", sum(e["category"] == "performance"
                                                             for e in c["decisions"]["episodes"])) for c in cases
    )}
    totals["analysis_ms_p50_p95"] = np.quantile([c["analysis_ms"] for c in cases], [.5, .95]).tolist()
    return totals


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", default="2b0d2f14-fc48-48ae-aa01-088dd7f310cc")
    parser.add_argument("--output", type=Path, default=MODEL_ROOT / "drift-revision")
    parser.add_argument("--numerical-only", action="store_true")
    args = parser.parse_args()
    records = numerical()
    settings, numeric_summary = numeric_settings(records)
    if args.numerical_only:
        print(json_bytes({"settings": settings, "summary": numeric_summary, "cases": records}).decode())
        return
    args.output.mkdir(parents=True, exist_ok=True)
    calibration_path, report_path = (args.output / f"drift-{stem}.json" for stem in ("calibration", "experiment"))
    if calibration_path.exists() or report_path.exists():
        parser.error("Choose a fresh output directory; existing results are immutable")
    original_calibration = MODEL_ROOT / "drift-calibration.json"
    original_experiment = MODEL_ROOT / "drift-experiment.json"
    prior = json.loads(original_calibration.read_bytes())
    original = json.loads(original_experiment.read_bytes())
    with Session() as db:
        legacy = reference_fit(db, args.reference)
        reference = revised_reference_fit(db, args.reference)
    if digest(legacy) != prior["reference_digest"]:
        raise ValueError("The initial calibration requires the original reference and runtime")
    for key, floor in prior["floors"].items():
        legacy["parameters"][key]["floor"] = floor
    root, manifest, rows = development_manifest(reference["manifest_sha256"])
    _, holdout = development_cohorts(rows)
    if manifest != prior["manifest_sha256"]:
        raise ValueError("The original and revised experiments require an identical development manifest")
    calibration_rows = [r for r in holdout if r["group"] in prior["groups"]]
    assessment_rows = [r for r in holdout if r["group"] in original["summary"]["assessment_groups"]]
    cache, calibration_cases, unsupported = {}, [], []
    for scenario in SCENARIOS:
        try:
            case = generate(root, calibration_rows, scenario, 24, 42, cache, onset=9, audit_classes=True)
        except ValueError as exc:
            if not str(exc).startswith("Insufficient"):
                raise
            unsupported.append({"scenario": scenario, "reason": str(exc)})
            continue
        calibration_cases.append(revised_case(case, reference, settings, "PageHinkley"))
    scores = summarize(calibration_cases)
    evidence = qualification_evidence(calibration_cases, ALGORITHMS)
    policy = select_operational(evidence)
    calibration = {"revision": REVISION, "profile": REVISION, "policy": policy, "settings": settings,
                   "reference_digest": digest(reference), "manifest_sha256": manifest, "seed": 42,
                   "groups": prior["groups"], "development_only": True, "numerical_summary": numeric_summary,
                   "floors": {k: v["floor"] for k, v in reference["parameters"].items()},
                   "calibration_summary": scores, "qualification": evidence, "unsupported_calibration": unsupported,
                   "original_calibration_sha256": sha(original_calibration),
                   "original_experiment_sha256": sha(original_experiment)}
    paired, revised, long_original, long_revised = [], [], [], []
    plans = {(c["scenario"], c["seed"]): c["plan"] for c in original["assessment"]}
    for seed, count, onset in ((17, 36, 13), (29, 36, 13), (71, 56, 21)):
        for scenario in SCENARIOS:
            case = generate(root, assessment_rows, scenario, count, seed, cache, onset=onset, audit_classes=True)
            if seed != 71 and case["plan"] != plans[scenario, seed]:
                raise ValueError("Initial and revised paired plans must be identical")
            initial = evaluate_case(case, legacy, prior["profile"], prior["policy"])
            updated = revised_case(case, reference, settings, policy)
            (long_original if seed == 71 else paired).append(initial)
            (long_revised if seed == 71 else revised).append(updated)
    group_sensitivity = []
    for group, size in Counter(r["group"] for r in assessment_rows).most_common(2):
        subset = [r for r in assessment_rows if r["group"] != group]
        for scenario in ("stable", "fabric_appearance"):
            case = generate(root, subset, scenario, 32, 79, cache, audit_classes=True)
            group_sensitivity.append({"omitted_group": group, "omitted_images": size,
                                      "original": evaluate_case(case, legacy, prior["profile"], prior["policy"]),
                                      "revised": revised_case(case, reference, settings, policy)})
    initial_summary, revised_summary = summarize(paired, prior["policy"]), summarize(revised, policy)
    report = {"calibration": calibration, "numeric": records, "calibration_cases": calibration_cases,
              "original_summary": initial_summary, "revised_summary": revised_summary,
              "long_original_summary": summarize(long_original, prior["policy"]),
              "long_revised_summary": summarize(long_revised, policy),
              "paired_original": paired, "paired_revised": revised, "long_original": long_original,
              "long_revised": long_revised, "group_sensitivity": group_sensitivity,
              "dashboard_cases": [{k: c[k] for k in ("scenario", "seed", "onset", "results", "analysis_ms")}
                                  for c in revised + long_revised],
              "distinct_images": len({row["sample"] for c in revised + long_revised for row in c["plan"]}),
              "measured_image_variants": len(cache)}
    report_path.write_bytes(json_bytes(report))
    calibration_path.write_bytes(json_bytes(calibration))
    print(json_bytes({key: report[key] for key in ("calibration", "original_summary", "revised_summary",
                                                 "long_original_summary", "long_revised_summary",
                                                 "distinct_images", "measured_image_variants")}).decode())


if __name__ == "__main__":
    main()

