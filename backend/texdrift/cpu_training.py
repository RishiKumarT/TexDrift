"""Child process for the bounded, approved CPU job. No registry or deployment writes."""
import argparse
import hashlib
import json
import re
import shutil
import time
from pathlib import Path
from zipfile import ZipFile

from .training_data import NAMES, json_bytes, sha
from .yolo_pipeline import RESULT_FILES, load_detector, setup_runtime

FIT_KEYS = ("epochs", "imgsz", "batch", "seed", "workers", "deterministic", "optimizer",
            "lr0", "mosaic", "scale", "translate", "amp", "close_mosaic")


def unpack(bundle, expected, root):
    if sha(bundle) != expected:
        raise ValueError("CPU training archive checksum differs")
    with ZipFile(bundle) as archive:
        job = json.loads(archive.read("job.json"))
        samples = json.loads(archive.read("samples.json"))
        if job["classes"] != NAMES or job["training"]["venue"] != "local_cpu" or set(samples) != {"train", "val"}:
            raise ValueError("Unexpected CPU job or class order")
        allowed = {"data.yaml", "samples.json", "weights/initializer.pt"}
        for split, rows in samples.items():
            for row in rows:
                if (not re.fullmatch(r"[0-9a-f]{24}", row["id"]) or
                        row["partition"] not in (("train", "adaptation") if split == "train" else ("train_val",)) or
                        not re.fullmatch(rf"images/{split}/{row['id']}\.(jpg|jpeg|png)", row["image"]) or
                        row["label"] != f"labels/{split}/{row['id']}.txt"):
                    raise ValueError("Unauthorized CPU training package member")
                allowed.update((row["image"], row["label"]))
        if (len(archive.namelist()) != len(allowed) + 1 or set(job["files"]) != allowed
                or set(archive.namelist()) != allowed | {"job.json"}):
            raise ValueError("Archive differs from the allowlisted manifest")
        for name in allowed:
            raw = archive.read(name)
            if hashlib.sha256(raw).hexdigest() != job["files"][name]:
                raise ValueError(f"Invalid package member: {name}")
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(raw)
    if sha(root / "weights/initializer.pt") != job["parent"]["checkpoint_sha256"]:
        raise ValueError("CPU initializer differs from parent")
    return job


def train_cpu(bundle, expected, work, output):
    job = unpack(bundle, expected, work / "dataset")
    root, plan = (work / "dataset").resolve(), job["training"]
    runtime = setup_runtime("cpu", plan["threads"])
    model = load_detector(root / "weights/initializer.pt")

    def progress(trainer):
        path = work / "progress.json"
        temporary = work / "progress.tmp"
        temporary.write_bytes(json_bytes({"epoch": trainer.epoch + 1, "epochs": plan["epochs"]}))
        temporary.replace(path)

    model.add_callback("on_fit_epoch_end", progress)
    runtime_yaml = root / "runtime.yaml"
    runtime_yaml.write_bytes(json_bytes({"path": str(root), "train": "images/train", "val": "images/val",
                                         "names": dict(enumerate(NAMES))}))
    options = {key: plan[key] for key in FIT_KEYS}
    started = time.perf_counter()
    model.train(data=str(runtime_yaml), device="cpu", project=str(work.resolve()), name="fit",
                resume=False, save=True, **options)
    duration = time.perf_counter() - started
    fit = Path(model.trainer.save_dir)
    for name in ("best.pt", "last.pt"):
        shutil.copyfile(fit / "weights" / name, output / name)
    for name in ("args.yaml", "results.csv"):
        shutil.copyfile(fit / name, output / name)
    start_validation = time.perf_counter()
    evaluation = load_detector(output / "best.pt").val(
        data=str(runtime_yaml), device="cpu", imgsz=plan["imgsz"], batch=plan["batch"], workers=0,
        plots=True, conf=.001, iou=.7, project=str(work.resolve()), name="internal-validation")
    internal_duration = time.perf_counter() - start_validation
    shutil.copyfile(Path(evaluation.save_dir) / "confusion_matrix.png", output / "confusion_matrix.png")
    scores = dict(zip(("precision", "recall", "map50", "map50_95"), map(float, evaluation.box.mean_results())))
    (output / "metrics.json").write_bytes(json_bytes({"cohort": "internal_train_val_subset", "overall": scores}))
    (output / "run.json").write_bytes(json_bytes({
        "architecture": "yolo11n", "classes": NAMES, "origin": "local_cpu",
        "job_id": job["job_id"], "initiation_mode": job["initiation_mode"], "config": plan,
        "parent": job["parent"], "package_sha256": expected, "samples_sha256": job["files"]["samples.json"],
        "contract_sha256": job["contract_sha256"], "runtime": runtime, "duration_s": duration,
        "internal_validation_duration_s": internal_duration,
        "artifacts": {name: sha(output / name) for name in RESULT_FILES if name not in {"run.json", "training.log"}},
    }))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("bundle", type=Path)
    parser.add_argument("sha256")
    parser.add_argument("work", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    train_cpu(args.bundle, args.sha256, args.work, args.output)
