"""Reduced CPU training fallback for an audited TexDrift YOLO export."""
import argparse
import json
import random
import shutil
from pathlib import Path


def subset(source, target, split, count, seed):
    rows = json.loads((source / f"{split}.json").read_text(encoding="utf-8"))
    random.Random(seed).shuffle(rows)
    remaining = {box[0] for row in rows for box in row["boxes"]}
    selected = []
    while remaining:
        row = max(rows, key=lambda sample: len({box[0] for box in sample["boxes"]} & remaining))
        covered = {box[0] for box in row["boxes"]} & remaining
        selected.append(row)
        remaining -= covered
        rows.remove(row)
    if len(selected) > count:
        raise ValueError("Increase the subset cap to preserve class coverage")
    selected.extend(rows[:count - len(selected)])
    for row in selected:
        image = Path(row["image"])
        label = Path("labels", split, image.with_suffix(".txt").name)
        for relative in (image, label):
            destination = target / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / relative, destination)
    (target / f"{split}.json").write_text(json.dumps(selected, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--weights", default="yolo11n.pt")
    parser.add_argument("--train-images", type=int, default=128)
    parser.add_argument("--val-images", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if min(args.train_images, args.val_images, args.epochs) < 1:
        parser.error("Image caps and epoch budget must be positive")

    from ultralytics import YOLO

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    for split, count in (("train", args.train_images), ("train_val", args.val_images)):
        subset(args.dataset, output, split, count, args.seed)
    config = json.loads((args.dataset / "data.yaml").read_text(encoding="utf-8"))
    config["path"] = str(output)
    yaml_path = output / "data.yaml"
    yaml_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    model = YOLO(args.weights)
    model.train(data=str(yaml_path), device="cpu", imgsz=416, workers=0, batch=4,
                epochs=args.epochs, seed=args.seed, project=str(output), name="train")
    metrics = YOLO(output / "train" / "weights" / "best.pt").val(
        data=str(yaml_path), device="cpu", imgsz=416, workers=0, batch=4,
        project=str(output), name="validation",
    )
    results = {
        "cohort": "train_val",
        "overall": {key: float(value) for key, value in metrics.results_dict.items()},
        "per_class": {
            metrics.names[int(class_id)]: dict(zip(
                ("precision", "recall", "mAP50", "mAP50-95"),
                map(float, metrics.box.class_result(index)),
            ))
            for index, class_id in enumerate(metrics.box.ap_class_index)
        },
    }
    (output / "training-validation-metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
