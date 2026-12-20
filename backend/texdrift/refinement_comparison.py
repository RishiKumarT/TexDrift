"""Read-only comparison of a validated P2 refinement against baseline version 1."""
import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

from .model_store import MODEL_ROOT
from .training_data import FROZEN, json_bytes, sha, training_subset
from .yolo_pipeline import load_detector, percentile, setup_runtime

BASELINE_ID = "ca728292-0319-47b4-857c-71697a781f70"
BASELINE_SHA = "c04bb66293937ad5bf496d8b7104e554699cdb460dcaa89409a84805872e1434"


def read(path):
    return json.loads(path.read_bytes())


def compare(candidate_id, output):
    from uuid import UUID

    candidate_id = str(UUID(candidate_id))
    if candidate_id == BASELINE_ID:
        raise ValueError("Choose the separately imported refinement run")
    baseline = MODEL_ROOT / "jobs" / BASELINE_ID
    candidate = MODEL_ROOT / "jobs" / candidate_id
    roots = [job / "result" for job in (baseline, candidate)]
    manifests = {key: value[1] for key, value in FROZEN.items()}
    provenance = [read(root / "run.json") for root in roots]
    if any(run["manifests"] != manifests for run in provenance):
        raise ValueError("Frozen manifest identity differs")
    if (provenance[1].get("parent", {}).get("checkpoint_sha256") != BASELINE_SHA
            or provenance[1]["config"]["epochs"] != 20
            or provenance[1]["config"]["smoke"]):
        raise ValueError("Expected the approved full refinement run")
    for root, hashes in zip(roots, provenance):
        if sha(root / "best.pt") != hashes["artifacts"]["best.pt"]:
            raise ValueError("Checkpoint checksum differs")
    if sha(roots[0] / "best.pt") != BASELINE_SHA:
        raise ValueError("Baseline version 1 checksum differs")

    validations = [read(root / "local-evaluation" / "metrics.json") for root in roots]
    original, refined = validations
    expected_config = {
        "device": "cpu", "imgsz": 640, "batch": 4, "confidence": .001,
        "nms_iou": .7, "negative_operating_confidence": .25,
    }
    if any(r["configuration"] != expected_config or r["cohort"] != "train_val"
           or r["images"] != 374 or r["negative_images"] != 80 for r in validations):
        raise ValueError("CPU evaluation configurations or cohorts differ")
    delta = {key: refined["overall"][key] - value for key, value in original["overall"].items()}
    class_delta = {
        cls: {key: refined["per_class"][cls][key] - value for key, value in values.items()}
        for cls, values in original["per_class"].items()
    }

    runtime = setup_runtime("cpu", 2)
    models = [load_detector(root / "best.pt") for root in roots]
    validation_root = baseline / "local-data"
    manifest = validation_root / "train_val.json"
    if sha(manifest) != FROZEN["train_val"][1]:
        raise ValueError("Benchmark validation manifest differs")
    samples = training_subset(read(manifest), 24, 42)
    images = [validation_root / row["image"] for row in samples]
    if any(hashlib.sha256(path.read_bytes()).hexdigest() != row["file_sha256"]
           for path, row in zip(images, samples)):
        raise ValueError("Benchmark image checksum differs")

    def timed(index, path):
        start = time.perf_counter()
        models[index].predict(str(path), device="cpu", imgsz=640, conf=.25, iou=.7, verbose=False)
        return (time.perf_counter() - start) * 1000

    for path in images[:3]:
        for index in (0, 1):
            timed(index, path)
    timings = [[], []]
    for pair, path in enumerate(images):
        for index in (pair % 2, 1 - pair % 2):
            timings[index].append(timed(index, path))
    latencies = [{"median_ms": statistics.median(values), "p95_ms": percentile(values, .95)}
                 for values in timings]
    fp_boxes = refined["false_positive_boxes_on_negatives"] - original["false_positive_boxes_on_negatives"]
    fp_images = refined["negative_images_with_predictions"] - original["negative_images_with_predictions"]
    needle = class_delta["Needle Mark Defect"]["recall"]
    yarn = class_delta["missing yarn Defect"]["precision"]
    gates = {
        "map50_95_gain": delta["map50_95"] >= .01,
        "map50_guard": delta["map50"] >= -.005,
        "precision_and_recall_guards": min(delta["precision"], delta["recall"]) >= -.02,
        "priority_classes": max(needle, yarn) >= .03 and min(needle, yarn) >= -.02,
        "negative_images": fp_images <= 2 and fp_boxes <= 3,
        "latency": latencies[1]["p95_ms"] <= min(500, 1.25 * latencies[0]["p95_ms"]),
    }
    result = {
        "baseline_id": BASELINE_ID, "candidate_id": candidate_id,
        "validation": dict(zip(("baseline", "refinement"), validations)),
        "overall_delta": delta, "per_class_delta": class_delta,
        "false_positive_delta": {"images": fp_images, "boxes": fp_boxes},
        "benchmark": {"runtime": runtime, "inputs": [row["id"] for row in samples],
                      "imgsz": 640, "confidence": .25, "iou": .7, "warmups_per_model": 3,
                      "latency_ms": dict(zip(("baseline", "refinement"), latencies))},
        "training_cost": {"baseline_s": provenance[0]["duration_s"],
                          "additional_s": provenance[1]["duration_s"],
                          "candidate_device": provenance[1]["runtime"]["device_name"]},
        "gates": gates,
        "recommendation": "review refinement" if all(gates.values()) else "retain version 1",
    }
    with output.open("xb") as file:
        file.write(json_bytes(result))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("candidate_id")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new comparison output path")
    print(json.dumps(compare(args.candidate_id, args.output), indent=2))


if __name__ == "__main__":
    main()

