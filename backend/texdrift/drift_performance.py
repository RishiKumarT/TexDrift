"""Released, class-comparable object detection audits."""
from math import sqrt

from .drift_engine import counts
from .replay_logic import score_predictions
from .training_data import NAMES

AUDIT_IMAGES = 12
MAX_MIN_DROP = .10
Z_90 = 1.282


def class_audit(predictions, boxes):
    return [score_predictions([p for p in predictions if p["class_id"] == index],
                              [b for b in boxes if b[0] == index])
            for index in range(len(NAMES))]


def class_totals(labels):
    return [{"tp": sum(label[index]["tp"] for label in labels),
             "fn": sum(label[index]["fn"] for label in labels)} for index in range(len(NAMES))]


def beta_moments(tp, fn):
    a, b = tp + .5, fn + .5
    return a / (a + b), a * b / ((a + b) ** 2 * (a + b + 1))


def performance_block(labels, baseline):
    audited = [label.get("by_class") for label in labels]
    totals = counts(labels)
    eligible = [i for i, ref in enumerate(baseline) if ref["tp"] + ref["fn"] >= 12]
    images = sum(any(row[i]["tp"] + row[i]["fn"] for i in eligible) for row in audited if row)
    current = class_totals([row for row in audited if row])
    tp = sum(current[i]["tp"] for i in eligible)
    fn = sum(current[i]["fn"] for i in eligible)
    support = tp + fn
    coverage = support / totals["defects"] if totals["defects"] else 0.
    evidence = {**totals, "comparable_images": images, "comparable_defects": support,
                "class_coverage": coverage, "comparable_recall": tp / support if support else None,
                "reference_expected_recall": None, "recall_loss": None, "loss_lower_bound": None,
                "minimum_drop": None, "supported_loss": False, "stage": "support",
                "status": "INSUFFICIENT_EVIDENCE", "class_totals": current}
    if len(labels) < AUDIT_IMAGES or images < 6 or support < 20 or coverage < .8:
        return evidence
    raw_expected, expected, variance = 0., 0., 0.
    for index in eligible:
        ref = baseline[index]
        weight = (current[index]["tp"] + current[index]["fn"]) / support
        mean, var = beta_moments(ref["tp"], ref["fn"])
        raw_expected += weight * ref["tp"] / (ref["tp"] + ref["fn"])
        expected += weight * mean
        variance += weight ** 2 * var
    mean, var = beta_moments(tp, fn)
    loss = raw_expected - tp / support
    lower = expected - mean - Z_90 * sqrt(variance + var)
    minimum_drop = min(MAX_MIN_DROP, .5 * raw_expected)
    if minimum_drop == 0:
        return {**evidence, "reference_expected_recall": raw_expected,
                "status": "INSUFFICIENT_HEADROOM", "stage": "baseline_headroom"}
    stage = "effect_floor" if loss < minimum_drop else "uncertainty" if lower <= 0 else "eligible"
    supported_loss = stage == "eligible"
    return {**evidence, "reference_expected_recall": raw_expected, "recall_loss": loss,
            "loss_lower_bound": lower, "minimum_drop": minimum_drop, "stage": stage, "supported_loss": supported_loss,
            "status": "DETERIORATION_EVIDENCE" if supported_loss else "NO_DETERIORATION_DETECTED"}

