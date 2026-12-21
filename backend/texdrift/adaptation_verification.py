"""Read-only P5 development evidence and synthetic policy decision matrix."""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from .adaptation_evidence import project, released_support
from .adaptation_policy import PolicyConfig, capacity, decide

ANCHORS = json.loads(Path(__file__).with_name("adaptation_cost_anchors.json").read_bytes())
AUDIT_REFERENCE = [{"tp": 48, "fn": 148}, {"tp": 3, "fn": 19}, {"tp": 2, "fn": 21}, {"tp": 1, "fn": 14}]
EMPTY = {"images": 0, "groups": 0, "class_boxes": [0] * 4, "historical_ready": True, "unreleased": 247, "released_samples": []}
HISTORY = {"cooldown": False, "duplicate": False, "pending": False, "failed_fine_tune": False}


def synthetic_evidence():
    stamp = datetime(2000, 1, 1, tzinfo=timezone.utc)
    boxes = [99, 45, 72, 40]
    samples = [{"id": f"{i:024x}", "group": f"group-{i % 22}", "file_sha256": f"{i:064x}",
                "released_at": stamp.isoformat(), "class_boxes": [int(i < n) for n in boxes]} for i in range(205)]
    adaptation = {**EMPTY, **released_support(samples, stamp), "released_samples": samples, "unreleased": 42}
    return {"drift": [], "performance": {"supported_loss": True, "recall_loss": .19, "loss_lower_bound": .07},
            "audit": {"images": 72, "groups": 14, "blocks": 4, "affected": [0, 2], "affected_opportunities": 80},
            "adaptation": adaptation, "history": HISTORY.copy(), "reliability": None}


def summarize(evidence, config):
    budget = capacity(config)
    record = decide(evidence, config, budget, ANCHORS)
    return {"action": record["selected_action"], "state": record["state"], "reason": record["explanation"],
            "options": record["options"], "budget": budget, "causation": record["causation"]}


def archive_cases(report, groups, config):
    cases = []
    for name in ("paired_revised", "long_revised"):
        for case in report[name]:
            analysis = case["decisions"]
            latest = analysis["timeline"][-1]
            model = {k: latest[k] for k in ("model_id", "model_version", "deployment_generation")}
            sources = {source: {"id": sample["sample"], "group": groups[sample["sample"]]}
                       for source, sample in enumerate(case["plan"], 1)}
            evidence = project(analysis, model, case["count"], sources, AUDIT_REFERENCE, development_archive=True)
            evidence.update(adaptation=EMPTY, history=HISTORY, reliability=None)
            cases.append({"scenario": case["scenario"], "seed": case["seed"], "trace": name,
                          "episode_categories": [e["category"] for e in evidence["episodes"]],
                          "audit_images": evidence["audit"]["images"], "audit_groups": evidence["audit"]["groups"],
                          "result": summarize(evidence, config)})
    return cases


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--development-manifest", type=Path)
    args = parser.parse_args()
    full, no_gpu = PolicyConfig(gpu_minutes=60), PolicyConfig()
    evidence = synthetic_evidence()
    output = {"synthetic": {
        "supported_with_gpu": summarize(evidence, full),
        "same_evidence_no_gpu": summarize(evidence, no_gpu),
        "same_evidence_no_gpu_or_labels": summarize(evidence, PolicyConfig(labels=0)),
        "same_evidence_cpu_unknown": summarize(evidence, PolicyConfig(venue="local_cpu", labels=0)),
        "failed_fine_tune": summarize({**evidence, "history": {**HISTORY, "failed_fine_tune": True}}, full),
    }}
    if args.archive and args.development_manifest:
        rows = json.loads(args.development_manifest.read_bytes())
        if any(item["partition"] != "development" for item in rows):
            parser.error("Only a development manifest can supply archived audit group metadata")
        groups = {item["id"]: item["group"] for item in rows}
        output["genuine_development"] = archive_cases(json.loads(args.archive.read_bytes()), groups, no_gpu)
    print(json.dumps(output, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

