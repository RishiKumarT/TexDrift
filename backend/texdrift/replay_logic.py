"""Deterministic development replay plans and released-label matching."""
import random
from collections import defaultdict
from typing import Literal

from PIL import ImageEnhance
from pydantic import BaseModel, Field

from .training_data import NAMES


class ReplayConfig(BaseModel):
    partition: Literal["development"] = "development"
    scenario: Literal["stable", "brightness_abrupt", "brightness_gradual", "contrast",
                      "class_mix", "fabric_appearance"] = "stable"
    seed: int = 42
    fps: float = Field(default=1.5, ge=.1, le=5)
    count: int = Field(default=24, ge=4, le=217)
    onset: int = Field(default=9, ge=2, le=217)
    duration: int = Field(default=8, ge=2, le=217)
    factor: float = Field(default=.65, ge=.15, le=1.8)
    target_class: int = Field(default=0, ge=0, lt=len(NAMES))
    target_fraction: float = Field(default=.75, ge=.5, le=1)
    label_delay: int = Field(default=3, ge=0, le=217)


def development_cohorts(rows):
    by_group = defaultdict(list)
    for row in sorted(rows, key=lambda r: r["id"]):
        if row["partition"] != "development":
            raise ValueError("Only development images are eligible")
        by_group[row["group"]].append(row)
    groups = sorted(by_group)
    random.Random(42).shuffle(groups)
    reference, replay = [], []
    for group in groups:
        (reference if len(reference) < 100 else replay).extend(by_group[group])
    if not reference or not replay:
        raise ValueError("Development partition lacks separate reference and replay groups")
    return reference, replay


def plan_stream(rows, cfg):
    if cfg.count > len(rows):
        raise ValueError(f"Only {len(rows)} unique images in this cohort")
    if cfg.scenario != "stable" and not 2 <= cfg.onset <= cfg.count:
        raise ValueError("Onset must be within the replay")
    if cfg.scenario == "brightness_gradual" and cfg.onset + cfg.duration - 1 > cfg.count:
        raise ValueError("The entire brightness ramp must fit in the replay")
    pool = sorted(rows, key=lambda r: r["id"])
    rng = random.Random(cfg.seed)
    rng.shuffle(pool)
    before = cfg.onset - 1
    after = cfg.count - before
    if cfg.scenario == "fabric_appearance":
        by_group = defaultdict(list)
        for row in pool:
            by_group[row["group"]].append(row)
        left, right = [], list(pool)
        for group, cohort in by_group.items():
            kept = [row for row in right if row["group"] != group]
            if len(kept) >= after:
                left.extend(cohort)
                right = kept
            if len(left) >= before:
                break
        if len(left) < before:
            raise ValueError("Insufficient disjoint capture groups for the requested onset/count")
        pool = left[:before] + right[:after]
    elif cfg.scenario == "class_mix":
        target = [row for row in pool if any(b[0] == cfg.target_class for b in row["boxes"])]
        other = [row for row in pool if not any(b[0] == cfg.target_class for b in row["boxes"])]
        demand = round(after * cfg.target_fraction)
        if len(target) < demand or len(other) < cfg.count - demand:
            raise ValueError("Insufficient class support for requested enriched phase and clean prefix")
        suffix = target[:demand] + other[before:before + after - demand]
        rng.shuffle(suffix)
        pool = other[:before] + suffix

    plan = []
    for seq, row in enumerate(pool[:cfg.count], 1):
        kind, factor = None, 1.0
        if cfg.scenario in {"brightness_abrupt", "brightness_gradual", "contrast"} and seq >= cfg.onset:
            kind = "contrast" if cfg.scenario == "contrast" else "brightness"
            fraction = min(1, (seq - cfg.onset + 1) / cfg.duration) if cfg.scenario == "brightness_gradual" else 1
            factor += (cfg.factor - 1) * fraction
        plan.append({"sample": row["id"], "image": row["image"], "sha256": row["file_sha256"],
                     "sequence": seq, "logical_seconds": (seq - 1) / cfg.fps,
                     "transform": kind, "factor": factor})
    return plan


def transform(image, entry):
    if entry["transform"] == "brightness":
        return ImageEnhance.Brightness(image).enhance(entry["factor"])
    if entry["transform"] == "contrast":
        return ImageEnhance.Contrast(image).enhance(entry["factor"])
    return image


def prediction_signals(predictions):
    confidence = [p["confidence"] for p in predictions]
    return {
        "count": len(predictions), "present": bool(predictions),
        "class_counts": [sum(p["class_id"] == index for p in predictions) for index in range(len(NAMES))],
        "confidence": confidence,
        "mean_confidence": sum(confidence) / len(confidence) if confidence else None,
        "max_confidence": max(confidence, default=None),
    }


def overlap(a, b):
    x = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    y = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = x * y
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / union if union > 0 else 0


def score_predictions(predictions, labels, threshold=.5):
    remaining = set(range(len(labels)))
    tp = 0
    for prediction in sorted(predictions, key=lambda p: -p["confidence"]):
        options = [(overlap(prediction["xyxy"], labels[i][1:]), -i)
                   for i in remaining if labels[i][0] == prediction["class_id"]]
        iou, index = max(options, default=(0, 0))
        if iou >= threshold:
            remaining.remove(-index)
            tp += 1
    return {"tp": tp, "fp": len(predictions) - tp, "fn": len(remaining), "iou": threshold,
            "miss_fraction": len(remaining) / len(labels) if labels else None}

