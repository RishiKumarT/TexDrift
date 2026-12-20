"""YOLO11n training, evaluation and CPU benchmark shared by local and external runs."""
import argparse
import importlib.metadata
import json
import math
import os
import statistics
import platform
import shutil
import time
import urllib.request
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

from .training_data import CONFIG, FROZEN, NAMES, WEIGHTS_URL, json_bytes, sha, training_subset, unpack_bundle

RESULT_FILES = ("best.pt", "last.pt", "results.csv", "args.yaml", "metrics.json", "run.json",
                "training.log", "confusion_matrix.png")


def pretrained(directory):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "yolo11n.pt"
    if not path.exists():
        temporary = path.with_suffix(".download")
        try:
            with urllib.request.urlopen(WEIGHTS_URL, timeout=60) as remote, temporary.open("wb") as local:
                shutil.copyfileobj(remote, local)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    return path.resolve()


def identifier(names):
    mapping = dict(enumerate(names)) if isinstance(names, list) else names
    return [mapping[key] for key in sorted(mapping, key=int)]


def load_detector(checkpoint):
    from ultralytics import YOLO
    from ultralytics.nn.tasks import yaml_model_load

    model = YOLO(str(checkpoint), task="detect")
    reference = yaml_model_load("yolo11n.yaml")
    if identifier(model.names) != NAMES or model.task != "detect":
        raise ValueError("Checkpoint class mapping or detection task differs")
    if any(model.model.yaml.get(key) != reference.get(key) for key in ("scale", "backbone", "head")):
        raise ValueError("Checkpoint architecture differs from YOLO11n")
    return model


def setup_runtime(device, threads):
    import torch

    if device != "cpu" and not torch.cuda.is_available():
        raise RuntimeError("Select a GPU runtime and confirm CUDA availability")
    torch.set_num_threads(threads)
    return {
        "platform": platform.platform(), "processor": platform.processor() or platform.machine(), "logical_cpus": os.cpu_count(),
        "device": device, "threads": threads,
        "device_name": platform.processor() if device == "cpu" else torch.cuda.get_device_name(int(device)),
        "versions": {name: importlib.metadata.version(name) for name in ("torch", "torchvision", "ultralytics")},
    }


def dataset_config(root):
    file = root / "runtime.yaml"
    file.write_bytes(json_bytes({"path": str(root.resolve()), **CONFIG}))
    return file


def subset(source, output, caps, seed):
    output.mkdir()
    for split, cap in zip(FROZEN, caps):
        rows = training_subset(json.loads((source / f"{split}.json").read_bytes()), cap, seed)
        for row in rows:
            image = Path(row["image"])
            label = Path("labels", split, image.with_suffix(".txt").name)
            for relative in (image, label):
                target = output / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source / relative, target)
        (output / f"{split}.json").write_bytes(json_bytes(rows))


def percentile(values, q):
    return sorted(values)[max(0, math.ceil(len(values) * q) - 1)]


def evaluate(checkpoint, root, output, *, device, imgsz, batch):
    output.mkdir(parents=True, exist_ok=True)
    model = load_detector(checkpoint)
    val_conf, nms_iou, operating_conf = .001, .7, .25
    metrics = model.val(data=str(dataset_config(root)), device=device, imgsz=imgsz, batch=batch,
                        workers=0, conf=val_conf, iou=nms_iou, plots=True,
                        project=str(output), name="validation", exist_ok=True)
    rows = json.loads((root / "train_val.json").read_bytes())
    negatives = [str(root / row["image"]) for row in rows if not row["boxes"]]
    box_counts, speeds = [], []
    for path in negatives:
        prediction = model.predict(path, device=device, imgsz=imgsz, conf=operating_conf,
                                   iou=nms_iou, verbose=False)[0]
        box_counts.append(len(prediction.boxes))
        speeds.append(sum(prediction.speed.values()))
    keys = ("precision", "recall", "map50", "map50_95")
    per_class = {
        NAMES[int(cls)]: dict(zip(keys, map(float, metrics.box.class_result(index))))
        for index, cls in enumerate(metrics.box.ap_class_index)
    }
    if set(per_class) != set(NAMES):
        raise ValueError("Validation did not measure all four frozen classes")
    result = {
        "configuration": {"device": device, "imgsz": imgsz, "batch": batch, "confidence": val_conf,
                          "nms_iou": nms_iou, "negative_operating_confidence": operating_conf},
        "cohort": "train_val", "images": len(rows),
        "overall": dict(zip(keys, map(float, metrics.box.mean_results()))),
        "per_class": per_class,
        "negative_images": len(negatives), "negative_images_with_predictions": sum(n > 0 for n in box_counts),
        "false_positive_boxes_on_negatives": sum(box_counts),
        "negative_prediction_preprocess_inference_postprocess_ms": {
            "p50": percentile(speeds, .5), "p95": percentile(speeds, .95),
        },
        "confusion_matrix": metrics.confusion_matrix.matrix.tolist(),
    }
    (output / "metrics.json").write_bytes(json_bytes(result))
    return result


def train(bundle, output, config, *, resume=None):
    from ultralytics import YOLO

    runtime = setup_runtime(config["device"], config["threads"])
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    full = output / "dataset"
    if not (resume and full.is_dir()):
        unpack_bundle(bundle, full)
    root = full
    if config["smoke"]:
        root = output / "smoke-data"
        if not (resume and root.is_dir()):
            subset(full, root, (32, 24), config["seed"])
    initial = pretrained(output / "initial")
    model = YOLO(str(resume or initial))
    parameters = {key: config[key] for key in ("device", "imgsz", "batch", "epochs", "seed")}
    started = time.perf_counter()
    log = output / "training.log"

    def record_epoch(trainer):
        with log.open("a", encoding="utf-8") as stream:
            stream.write(f"epoch={trainer.epoch + 1} elapsed_s={time.perf_counter() - started:.3f} {trainer.metrics}\n")

    model.add_callback("on_fit_epoch_end", record_epoch)
    config_path = dataset_config(root)
    model.train(data=str(config_path), project=str(output), name="fit", exist_ok=True, workers=0,
                deterministic=True, resume=bool(resume), save=True, **parameters)
    duration = time.perf_counter() - started
    fit = Path(model.trainer.save_dir)
    for name in ("best.pt", "last.pt"):
        shutil.copyfile(fit / "weights" / name, output / name)
    for name in ("results.csv", "args.yaml"):
        shutil.copyfile(fit / name, output / name)
    metrics = evaluate(output / "best.pt", root, output, device=config["device"],
                       imgsz=config["imgsz"], batch=config["batch"])
    shutil.copyfile(output / "validation" / "confusion_matrix.png", output / "confusion_matrix.png")
    metadata = {
        "architecture": "yolo11n", "classes": NAMES,
        "manifests": {split: digest for split, (_, digest) in FROZEN.items()},
        "training_bundle_sha256": sha(bundle), "pretrained_sha256": sha(initial),
        "pretrained_url": WEIGHTS_URL, "runtime": runtime, "config": config,
        "origin": "local_cpu" if config["device"] == "cpu" else "external_gpu",
        "duration_s": duration, "resumed": bool(resume),
        "artifacts": {name: sha(output / name) for name in RESULT_FILES if name != "run.json"},
    }
    (output / "run.json").write_bytes(json_bytes(metadata))
    with ZipFile(output / "texdrift-yolo11n-results.zip", "w", ZIP_STORED) as archive:
        for name in RESULT_FILES:
            archive.write(output / name, name)
    return metrics


def benchmark(bundle, output, *, count, threads):
    import psutil
    from ultralytics import YOLO

    runtime = setup_runtime("cpu", threads)
    root = output / "benchmark-data"
    unpack_bundle(bundle, root)
    cohort = json.loads((root / "train_val.json").read_bytes())
    rows = training_subset(cohort, count, 42)
    paths = [str(root / row["image"]) for row in rows]
    checkpoint = pretrained(output / "initial")
    report = {"runtime": runtime, "inputs": [row["id"] for row in rows],
              "checkpoint_sha256": sha(checkpoint), "warmup_calls": 3, "results": {}}
    process = psutil.Process()
    for size in (320, 640):
        start = time.perf_counter()
        model = YOLO(str(checkpoint))
        load_seconds = time.perf_counter() - start

        def predict(path):
            start = time.perf_counter()
            model.predict(path, device="cpu", imgsz=size, verbose=False)
            return (time.perf_counter() - start) * 1000

        warmup = [predict(path) for path in paths[:3]]
        process.cpu_percent(None)
        timings, memory = [], []
        for path in paths:
            timings.append(predict(path))
            memory.append(process.memory_info().rss / 2**20)
        elapsed = sum(timings)
        report["results"][size] = {
            "load_s": load_seconds, "warmup_ms": warmup, "p50_ms": statistics.median(timings),
            "p95_ms": percentile(timings, .95), "fps": len(paths) * 1000 / elapsed,
            "process_cpu_percent": process.cpu_percent(None), "peak_sampled_rss_mib": max(memory),
        }
    report["recommended_imgsz"] = 640 if report["results"][640]["p95_ms"] <= 500 else 320
    report["meets_2fps_p95_budget"] = report["results"][report["recommended_imgsz"]]["p95_ms"] <= 500
    (output / "benchmark.json").write_bytes(json_bytes(report))
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("train", "benchmark"))
    parser.add_argument("bundle", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--imgsz", type=int, choices=(320, 640), default=640)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--samples", type=int, default=24)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if min(args.epochs, args.batch, args.threads, args.samples) < 1:
        parser.error("Epochs, batch, threads and samples must be positive")
    if args.mode == "benchmark":
        result = benchmark(args.bundle, args.output, count=args.samples, threads=args.threads)
    else:
        config = {key: getattr(args, key) for key in ("device", "epochs", "batch", "imgsz", "seed", "threads", "smoke")}
        result = train(args.bundle, args.output, config, resume=args.resume)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

