"""Paired, promotion-only evaluation for the separately authorized research run."""
import json
import random
import time

import numpy as np
from PIL import Image, ImageEnhance

from .replay_logic import score_predictions
from .training_data import NAMES, sha, validate_paths
from .yolo_pipeline import percentile


def promotion_rows(root, protocol):
    path = root / "promotion.json"
    if sha(path) != protocol["promotion"]["manifest_sha256"]:
        raise ValueError("Independent promotion manifest checksum differs")
    rows = json.loads(path.read_bytes())
    if len(rows) != 365 or any(row["partition"] != "promotion" for row in rows):
        raise ValueError("Expected only the frozen 365-image promotion cohort")
    validate_paths(rows, "promotion")
    if any(len({row[key] for row in rows}) != len(rows) for key in ("id", "decoded_sha256", "file_sha256")):
        raise ValueError("Duplicate source in promotion cohort")
    return rows


def counts(row, boxes, classes, confidences, cpu):
    labels = row["boxes"]
    operating = [{"class_id": c, "xyxy": box, "confidence": p} for c, box, p in zip(classes, boxes, confidences)
                 if p >= cpu["operating_confidence"]]
    result = [score_predictions([p for p in operating if p["class_id"] == cls],
                                [box for box in labels if box[0] == cls], cpu["matching_iou"])
              for cls in range(len(NAMES))]
    target = np.array([box[0] for box in labels], dtype=int)
    matched = np.zeros((len(classes), 10), dtype=bool)
    if len(labels) and len(boxes):
        refs = np.array(labels)[:, 1:]
        start = np.maximum(refs[:, None, :2], boxes[None, :, :2])
        end = np.minimum(refs[:, None, 2:], boxes[None, :, 2:])
        intersection = np.maximum(end - start, 0).prod(axis=-1)
        union = (refs[:, 2:] - refs[:, :2]).prod(axis=-1)[:, None] + (
            boxes[:, 2:] - boxes[:, :2]).prod(axis=-1)[None, :] - intersection
        ious = np.divide(intersection, union, out=np.zeros_like(intersection, dtype=float), where=union > 0)
        ious *= target[:, None] == classes[None, :]
        # Ultralytics detection matching: descending IoU, unique predictions then unique labels.
        for index, threshold in enumerate(np.linspace(.5, .95, 10)):
            pairs = np.argwhere(ious >= threshold)
            if len(pairs):
                pairs = pairs[ious[pairs[:, 0], pairs[:, 1]].argsort()[::-1]]
                pairs = pairs[np.unique(pairs[:, 1], return_index=True)[1]]
                pairs = pairs[np.unique(pairs[:, 0], return_index=True)[1]]
                matched[pairs[:, 1], index] = True
    return {"tp": matched, "conf": confidences, "classes": classes, "target": target,
            "operating": result, "negative": not labels, "negative_fp": len(operating) if not labels else 0}


def predictions(model, image, cpu, confidence):
    boxes = model.predict(image, device="cpu", imgsz=cpu["imgsz"], conf=confidence,
                          iou=cpu["nms_iou"], verbose=False)[0].boxes
    return boxes.xyxy.numpy(), boxes.cls.numpy().astype(int), boxes.conf.numpy()


def summarize(records):
    from ultralytics.utils.metrics import ap_per_class

    arrays = {key: np.concatenate([record[key] for record in records]) for key in ("tp", "conf", "classes", "target")}
    _, _, precision, recall, _, ap, indices, *_ = ap_per_class(*arrays.values())
    per_class = {}
    for index, cls in enumerate(indices):
        tally = {key: sum(r["operating"][int(cls)][key] for r in records)
                 for key in ("tp", "fp", "fn")}
        support = tally["tp"] + tally["fn"]
        per_class[NAMES[int(cls)]] = {"precision": float(precision[index]), "recall": float(recall[index]),
                                     "map50": float(ap[index, 0]), "map50_95": float(ap[index].mean()),
                                     "operating_recall": tally["tp"] / support if support else None, **tally}
    negatives = sum(r["negative"] for r in records)
    return {
        "overall": {key: float(np.mean([v[key] for v in per_class.values()]))
                    for key in ("precision", "recall", "map50", "map50_95")},
        "per_class": per_class, "negative_images": negatives,
        "negative_false_positive_rate": sum(r["negative_fp"] > 0 for r in records) / negatives if negatives else None,
        "negative_false_positive_boxes": sum(r["negative_fp"] for r in records),
    }


def bootstrap_macro(records, group_ids, draws, target_ids, deadline):
    from ultralytics.utils.metrics import compute_ap

    scores = np.zeros((len(draws), len(target_ids)))
    available = np.ones(len(draws), dtype=bool)
    for column, cls in enumerate(target_ids):
        labels = np.bincount(group_ids, weights=[sum(r["target"] == cls) for r in records],
                             minlength=draws.shape[1])
        selected = [record["classes"] == cls for record in records]
        conf = np.concatenate([record["conf"][mask] for record, mask in zip(records, selected)])
        order = conf.argsort()[::-1]
        true = np.concatenate([record["tp"][mask] for record, mask in zip(records, selected)])[order]
        groups = np.repeat(group_ids, [int(mask.sum()) for mask in selected])[order]
        for i, count in enumerate(draws):
            if i % 100 == 0 and time.perf_counter() >= deadline:
                raise TimeoutError("Independent validation reached the research CPU reservation")
            n = count @ labels
            if not n:
                available[i] = False
                continue
            weights = count[groups]
            keep = weights > 0
            if keep.any():
                tp = np.cumsum(true[keep] * weights[keep, None], axis=0)
                totals = weights[keep].cumsum()[:, None]
                scores[i, column] = np.mean([compute_ap(r, p)[0] for r, p in zip((tp / n).T, (tp / totals).T)])
    return scores.mean(axis=1), available


def guardrails(clean, timing, support, protocol):
    guard = protocol["guardrails"]
    current, candidate = clean["incumbent"], clean["candidate"]
    target = guard["primary_clean_macro_map5095_gain"]
    def macro(result):
        return sum(result["per_class"][name]["map50_95"] for name in target["classes"]) / len(target["classes"])

    checks = {
        "independent_support": support,
        "clean_target_macro_gain": macro(candidate) - macro(current) >= target["minimum_gain"],
        "clean_overall_map": current["overall"]["map50_95"] - candidate["overall"]["map50_95"]
        <= guard["maximum_clean_map5095_loss"],
        "clean_supported_recall": all(
            current["per_class"][name]["operating_recall"] - candidate["per_class"][name]["operating_recall"]
            <= guard["maximum_supported_clean_class_recall_loss"] for name in NAMES),
        "clean_negative_false_positive_rate": candidate["negative_false_positive_rate"]
        - current["negative_false_positive_rate"] <= guard["maximum_clean_negative_false_positive_image_rate_increase"],
        "cpu_p95": timing["candidate"]["p95_ms"] <= min(guard["maximum_cpu_p95_ms"],
                                                        guard["maximum_cpu_p95_ratio"] * timing["incumbent"]["p95_ms"]),
    }
    return checks


def evaluate_promotion(models, root, protocol, deadline):
    cpu, support = protocol["cpu"], protocol["support"]
    rows = promotion_rows(root, protocol)
    by_class = {
        name: {"boxes": sum(box[0] == cls for row in rows for box in row["boxes"]),
               "groups": len({row["group"] for row in rows if any(b[0] == cls for b in row["boxes"])})}
        for cls, name in enumerate(NAMES)
    }
    negatives = sum(not row["boxes"] for row in rows)
    supported = negatives >= support["minimum_negative_images"] and all(
        v["boxes"] >= support["minimum_positive_boxes_per_class"] and
        v["groups"] >= support["minimum_positive_groups_per_class"] for v in by_class.values())
    if not supported:
        return {"protocol_id": protocol["id"], "gates": {"independent_support": False},
                "support": {"per_class": by_class, "negative_images": negatives}}
    group_map = {group: i for i, group in enumerate(sorted({row["group"] for row in rows}))}
    group_ids = np.array([group_map[row["group"]] for row in rows])
    groups = len(group_map)
    draws = np.random.default_rng(support["seed"]).multinomial(
        groups, np.full(groups, 1 / groups), size=support["paired_bootstrap_draws"])
    target = [NAMES.index(name) for name in protocol["guardrails"]["primary_clean_macro_map5095_gain"]["classes"]]
    timing_indices = random.Random(cpu["timing_seed"]).sample(range(len(rows)), cpu["paired_timing_images"])
    timing_inputs = {}
    output = {}
    for name, factor in (("clean", None), ("shifted", protocol["promotion"]["secondary_robustness"]["factor"])):
        records = {key: [] for key in models}
        for i, row in enumerate(rows):
            if time.perf_counter() >= deadline:
                raise TimeoutError("Independent validation reached the research CPU reservation")
            path = root / row["image"]
            if name == "clean" and sha(path) != row["file_sha256"]:
                raise ValueError("Independent promotion image checksum differs")
            with Image.open(path) as image:
                pixels = image.convert("RGB")
            if pixels.size != (row["width"], row["height"]):
                raise ValueError("Independent promotion image geometry differs")
            if factor is not None:
                pixels = ImageEnhance.Brightness(pixels).enhance(factor)
            elif i in timing_indices:
                timing_inputs[i] = pixels
            for key, model in models.items():
                records[key].append(counts(row, *predictions(model, pixels, cpu, cpu["map_confidence"]), cpu))
        summary = {key: summarize(records[key]) for key in models}
        incumbent, base_mask = bootstrap_macro(records["incumbent"], group_ids, draws, target, deadline)
        candidate, candidate_mask = bootstrap_macro(records["candidate"], group_ids, draws, target, deadline)
        valid = base_mask & candidate_mask
        summary["paired_target_macro_map5095_interval"] = {
            "bounds_95": np.quantile((candidate - incumbent)[valid], [.025, .975]).tolist() if valid.any() else None,
            "valid_group_draws": int(valid.sum()),
        }
        output[name] = summary
    timings = {key: [] for key in models}
    for key, model in models.items():
        for i in timing_indices[:cpu["warmup_per_model"]]:
            predictions(model, timing_inputs[i], cpu, cpu["operating_confidence"])
    for position, i in enumerate(timing_indices):
        order = list(models) if position % 2 == 0 else reversed(models)
        for key in order:
            if time.perf_counter() >= deadline:
                raise TimeoutError("Independent validation reached the research CPU reservation")
            start = time.perf_counter()
            predictions(models[key], timing_inputs[i], cpu, cpu["operating_confidence"])
            timings[key].append((time.perf_counter() - start) * 1000)
    timing = {key: {"median_ms": float(np.median(values)), "p95_ms": percentile(values, .95)}
              for key, values in timings.items()}
    return {"protocol_id": protocol["id"], "cohort": "promotion", "images": len(rows),
            "support": {"groups": groups, "negative_images": negatives, "per_class": by_class},
            **output, "cpu_latency": timing, "timing_ids": [rows[i]["id"] for i in timing_indices],
            "gates": guardrails(output["clean"], timing, supported, protocol)}
