"""Portable access to the frozen P1 training and training-validation export."""
import hashlib
import json
import random
import re
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile, ZipInfo

NAMES = ["Needle Mark Defect", "hole Defect", "missing yarn Defect", "stain Defect"]
DATASET_ID = "5cddfde7-a927-4212-9d09-2450c8b3e2c6"
FROZEN = {
    "train": (1373, "def54e5f140cd106d8b9ac1606bd5ec28118547d66375b7aee69927d3d03c0b4"),
    "train_val": (374, "3b91e5a68a703a7d3c08e100ffab366f4e120c19a4393b768dcdd3d303ba08ce"),
}
CONFIG = {"train": "images/train", "val": "images/train_val", "names": dict(enumerate(NAMES))}
WEIGHTS_URL = "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def json_bytes(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def label_text(row):
    width, height = row["width"], row["height"]
    return "\n".join(
        f"{c} {(a+x)/2/width:.9f} {(b+y)/2/height:.9f} {(x-a)/width:.9f} {(y-b)/height:.9f}"
        for c, a, b, x, y in row["boxes"]
    )


def validate_paths(rows, split):
    for row in rows:
        item = row["image"]
        if not re.fullmatch(rf"images/{split}/{row['id']}\.(jpg|jpeg|png)", item) or not re.fullmatch(
            r"[0-9a-f]{24}", row["id"]
        ):
            raise ValueError("Unexpected image path in frozen manifest")


def frozen_rows(source):
    rows = {}
    for split, (count, expected) in FROZEN.items():
        path = source / f"{split}.json"
        if sha(path) != expected:
            raise ValueError(f"Frozen {split} manifest checksum differs")
        rows[split] = json.loads(path.read_bytes())
        if len(rows[split]) != count or any(r["partition"] != split for r in rows[split]):
            raise ValueError("Unexpected count or protected partition")
        validate_paths(rows[split], split)
    for key in ("id", "group", "decoded_sha256"):
        if {r[key] for r in rows["train"]} & {r[key] for r in rows["train_val"]}:
            raise ValueError(f"Partition leakage: {key}")
    return rows


def training_subset(rows, cap, seed):
    remaining = sorted(rows, key=lambda row: row["id"])
    random.Random(seed).shuffle(remaining)
    uncovered = set(range(len(NAMES)))
    chosen = []
    while uncovered:
        row = max(remaining, key=lambda item: len({b[0] for b in item["boxes"]} & uncovered))
        covered = {b[0] for b in row["boxes"]} & uncovered
        if not covered:
            raise ValueError("A class lacks support")
        uncovered -= covered
        remaining.remove(row)
        chosen.append(row)
    negative = next(row for row in remaining if not row["boxes"])
    chosen.append(negative)
    remaining.remove(negative)
    if cap < len(chosen):
        raise ValueError("Subset too small to retain every class and negatives")
    return chosen + remaining[:cap - len(chosen)]


def export_bundle(source, destination):
    rows = frozen_rows(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(".partial")
    try:
        with ZipFile(partial, "w", ZIP_STORED) as archive:
            archive.writestr(ZipInfo("data.yaml"), json_bytes(CONFIG))
            for split, cohort in rows.items():
                archive.writestr(ZipInfo(f"{split}.json"), (source / f"{split}.json").read_bytes())
                for row in cohort:
                    image = Path(row["image"])
                    label = Path("labels", split, image.with_suffix(".txt").name)
                    image_path = (source / image).resolve()
                    label_path = (source / label).resolve()
                    if not all(p.is_relative_to(source.resolve()) for p in (image_path, label_path)):
                        raise ValueError("Training file resolves outside the dataset")
                    raw = image_path.read_bytes()
                    if hashlib.sha256(raw).hexdigest() != row["file_sha256"]:
                        raise ValueError(f"Image checksum differs: {row['id']}")
                    expected = label_text(row)
                    if label_path.read_text(encoding="utf-8").splitlines() != expected.splitlines():
                        raise ValueError(f"YOLO label differs: {row['id']}")
                    archive.writestr(ZipInfo(image.as_posix()), raw)
                    archive.writestr(ZipInfo(label.as_posix()), expected)
        partial.replace(destination)
    finally:
        partial.unlink(missing_ok=True)


def unpack_bundle(bundle, destination):
    with ZipFile(bundle) as archive:
        files = set(archive.namelist())
        if len(files) != len(archive.infolist()):
            raise ValueError("Duplicate archive names")
        expected = {"data.yaml", "train.json", "train_val.json"}
        for split, (count, digest) in FROZEN.items():
            raw = archive.read(f"{split}.json")
            if hashlib.sha256(raw).hexdigest() != digest:
                raise ValueError("Bundle manifest checksum differs")
            rows = json.loads(raw)
            if len(rows) != count or any(r["partition"] != split for r in rows):
                raise ValueError("Unexpected bundle cohort")
            validate_paths(rows, split)
            for row in rows:
                image = row["image"]
                label = f"labels/{split}/{row['id']}.txt"
                expected.update((image, label))
                if hashlib.sha256(archive.read(image)).hexdigest() != row["file_sha256"]:
                    raise ValueError(f"Image checksum differs: {row['id']}")
                if archive.read(label).decode() != label_text(row):
                    raise ValueError(f"YOLO label differs: {row['id']}")
        if files != expected or json.loads(archive.read("data.yaml")) != json.loads(json_bytes(CONFIG)):
            raise ValueError("Unexpected bundle files or class mapping")
        destination.mkdir(parents=True, exist_ok=False)
        archive.extractall(destination)
    frozen_rows(destination)

