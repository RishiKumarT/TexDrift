"""Development qualification and frozen P4 policy provenance."""
import json
from hashlib import sha256
from pathlib import Path
from statistics import median

QUALIFICATION_SIGNALS = {
    "brightness_abrupt": {"brightness"},
    "brightness_gradual": {"brightness"},
    "contrast": {"contrast"},
    "class_mix": {"class_distance"},
    "fabric_appearance": {"embedding_distance"},
}
POLICY_PATH = Path(__file__).with_name("drift_policy_p4.json")


def qualification_evidence(cases, algorithms):
    """Count expected-signal hits with an identically sampled stable control."""
    controls = {(case["seed"], tuple(row["sample"] for row in case["plan"])): case
                for case in cases if case["onset"] is None}
    evidence = {algorithm: {"hits": [], "false_episodes": 0} for algorithm in algorithms}
    for case in cases:
        for algorithm, record in evidence.items():
            record["false_episodes"] += case["results"][algorithm]["stable_false_episodes"]
            control = controls.get((case["seed"], tuple(row["sample"] for row in case["plan"])))
            if case["onset"] is None or not control:
                continue
            expected = QUALIFICATION_SIGNALS[case["scenario"]]
            control_signals = {measure["signal"]
                               for event in control["decisions"]["episodes"] if event["algorithm"] == algorithm
                               for measure in event["evidence"]}
            hit = next((event for event in case["decisions"]["episodes"]
                        if event["algorithm"] == algorithm and event["category"] == case["expected_family"]
                        and case["onset"] <= event["sequence"] <= case["last_detection_sequence"]
                        and any(m["signal"] in expected - control_signals for m in event["evidence"])), None)
            if hit:
                record["hits"].append({"scenario": case["scenario"], "seed": case["seed"],
                                       "sequence": hit["sequence"], "delay_frames": hit["sequence"] - case["onset"]})
    return evidence


def select_operational(evidence):
    """Zero false confirmations cannot qualify without a controlled detection."""
    eligible = [algorithm for algorithm, row in evidence.items() if row["hits"]]
    if not eligible:
        return None
    return min(eligible, key=lambda algorithm: (
        evidence[algorithm]["false_episodes"], -len(evidence[algorithm]["hits"]),
        median(hit["delay_frames"] for hit in evidence[algorithm]["hits"]), algorithm,
    ))


def frozen_policy():
    record = json.loads(POLICY_PATH.read_bytes())
    if select_operational(record["development_evidence"]) != record["policy"]:
        raise ValueError("P4 policy does not agree with its frozen qualification evidence")
    for filename, expected in record["rule_source_sha256"].items():
        source = POLICY_PATH.with_name(filename).read_text(encoding="utf-8")
        if sha256(source.encode()).hexdigest() != expected:
            raise ValueError("P4 frozen decision rules differ from the running engine")
    return record

