"""Project only as-of operational drift and released audit evidence."""
import re
from collections import Counter
from datetime import datetime

from .adaptation_policy import MONITOR_POLICY
from .training_data import NAMES


def project(report, model, frontier, eligible_sources, baseline, *, development_archive=False):
    if report["processed"] != frontier:
        raise ValueError("Drift snapshot must match the decision frontier.")
    approved = report.get("policy_id") == MONITOR_POLICY or development_archive
    episodes = []
    for event in report["episodes"]:
        if (event["sequence"] > frontier or event["state"] != "DRIFT_CONFIRMED"
                or not all(event.get(key) == model[key] for key in ("model_id", "deployment_generation", "model_version"))):
            continue
        performance = event["algorithm"] == "LabelAudit" and event["category"] == "performance" and event["operational"]
        statistical = (approved and (event["operational"] or development_archive)
                       and event["algorithm"] == "PageHinkley" and event["category"] in ("visual", "prediction")
                       and event["persistence_checks"] >= 2 and event["severity_effect_floors"] >= 1)
        if performance or statistical:
            episodes.append({key: event[key] for key in (
                "id", "category", "algorithm", "sequence", "persistence_checks", "severity_effect_floors"
            )} | {"signals": [entry["signal"] for entry in event["evidence"]]})

    source_ids, pending, blocks = set(), [], []
    affected = Counter()
    latest_audit = None
    for step in report["timeline"]:
        if step["sequence"] > frontier or any(step.get(k) != model[k] for k in (
            "model_id", "deployment_generation", "model_version"
        )):
            continue
        for source in step["released_sources"]:
            if source in eligible_sources and source <= step["sequence"]:
                pending.append(source)
                source_ids.add(source)
        for block in step.get("completed_audits", []):
            members, pending = pending[:12], pending[12:]
            latest_audit = block if len(members) == 12 else None
            if latest_audit and block["supported_loss"]:
                blocks.append((step["sequence"], block, members))

    supported = [block for _, block, _ in blocks]
    for index, ref in enumerate(baseline):
        current_tp = sum(block["class_totals"][index]["tp"] for block in supported)
        n = current_tp + sum(block["class_totals"][index]["fn"] for block in supported)
        ref_n = ref["tp"] + ref["fn"]
        if n >= 12 and ref_n >= 12 and ref["tp"] / ref_n - current_tp / n >= .05:
            affected[index] = n
    audited = [eligible_sources[k] for k in sorted(source_ids)]
    performance_episode = next((item for item in reversed(episodes) if item["category"] == "performance"), None)
    performance = None
    if performance_episode and latest_audit:
        block = latest_audit
        performance = {key: block[key] for key in (
            "supported_loss", "recall_loss", "loss_lower_bound", "comparable_defects",
            "comparable_recall", "reference_expected_recall", "class_coverage"
        )}
    return {"drift": [item for item in episodes if item["category"] != "performance"],
            "performance": performance, "episodes": episodes, "monitor_policy": report.get("policy_id"),
            "audit": {"images": len({item["id"] for item in audited}),
                      "groups": len({item["group"] for item in audited}), "blocks": len(blocks),
                      "supporting_block_sequences": [seq for seq, _, _ in blocks],
                      "affected": sorted(affected), "affected_opportunities": sum(affected.values()),
                      "released_samples": audited}}



def released_support(samples, cutoff):
    """Compute support from timestamped, distinct released identities."""
    if not isinstance(samples, list):
        raise ValueError("Released sample identities must be an explicit list.")
    identities, groups = set(), set()
    totals = [0] * len(NAMES)
    for sample in samples:
        if not isinstance(sample, dict):
            raise ValueError("Invalid released sample provenance.")
        identity, group, checksum = (sample.get(key) for key in ("id", "group", "file_sha256"))
        if (not isinstance(identity, str) or not re.fullmatch(r"[a-f0-9]{24}", identity)
                or not isinstance(group, str) or not group or not isinstance(checksum, str)
                or not re.fullmatch(r"[a-f0-9]{64}", checksum) or identity in identities):
            raise ValueError("Invalid or duplicate released sample provenance.")
        try:
            released_at = datetime.fromisoformat(sample["released_at"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Released sample timestamp is missing or invalid.") from exc
        if released_at.utcoffset() is None or released_at > cutoff:
            raise ValueError("Released sample is outside the decision frontier.")
        boxes = sample.get("class_boxes")
        if (not isinstance(boxes, list) or len(boxes) != len(NAMES)
                or any(type(count) is not int or count < 0 for count in boxes)):
            raise ValueError("Released sample class counts are invalid.")
        identities.add(identity)
        groups.add(group)
        totals = [total + count for total, count in zip(totals, boxes)]
    return {"images": len(identities), "groups": len(groups), "class_boxes": totals}


def validate_released_support(evidence, cutoff):
    if "released_samples" not in evidence:
        raise ValueError("Released sample identities are required.")
    support = released_support(evidence["released_samples"], cutoff)
    if any(evidence.get(key) != value for key, value in support.items()):
        raise ValueError("Adaptation aggregates do not match released samples.")
