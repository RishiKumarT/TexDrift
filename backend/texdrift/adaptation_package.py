"""Deterministic, allowlisted P6 training inputs. This module never trains."""
import hashlib
import json
from collections import Counter, defaultdict, deque
from math import isfinite
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile, ZipInfo

from .training_data import CONFIG, NAMES, json_bytes, label_text, sha, validate_paths

TRAIN_ACTIONS = {"FINE_TUNE", "FULL_RETRAIN"}


def group_order(rows, seed):
    def rank(value):
        return hashlib.sha256(f"{seed}:{value}".encode()).digest()

    groups = defaultdict(list)
    for row in rows:
        groups[row["group"]].append(row)
    buckets = deque(deque(sorted(groups[group], key=lambda row: rank(row["id"])))
                    for group in sorted(groups, key=rank))
    while buckets:
        bucket = buckets.popleft()
        yield bucket.popleft()
        if bucket:
            buckets.append(bucket)


def select_training(historical, adaptation, validation, action, workload):
    if action not in TRAIN_ACTIONS:
        raise ValueError("Unsupported adaptation training action")
    cohorts = ((historical, "train"), (adaptation, "adaptation"), (validation, "train_val"))
    for cohort, split in cohorts:
        if not cohort or any(row["partition"] != split for row in cohort):
            raise ValueError("Only original training, released adaptation and internal validation are permitted")
    for key in ("id", "group", "decoded_sha256", "file_sha256"):
        seen = set()
        for cohort, _ in cohorts:
            values = {row[key] for row in cohort}
            if seen & values or (key != "group" and len(values) != len(cohort)):
                raise ValueError(f"Training source leakage or duplicate: {key}")
            seen.update(values)

    target = workload["historical_train_images"]
    expected = min(len(adaptation), len(historical)) if action == "FINE_TUNE" else len(historical)
    if target != expected or workload["images"] != target + len(adaptation):
        raise ValueError("Approved workload does not match eligible inputs")
    if action == "FINE_TUNE":
        ordered = list(group_order(historical, workload["seed"]))
        strata = [lambda row, index=index: any(box[0] == index for box in row["boxes"])
                  for index in range(len(NAMES))]
        strata.append(lambda row: not row["boxes"])
        selected = {}
        for matches in strata:
            chosen = next((row for row in ordered if matches(row)), None)
            if chosen is None:
                raise ValueError("Historical rehearsal lacks required class or negative support")
            selected[chosen["id"]] = chosen
        for row in ordered:
            if len(selected) >= target:
                break
            selected.setdefault(row["id"], row)
        if len(selected) != target:
            raise ValueError("Approved rehearsal count cannot retain all historical strata")
        historical = list(selected.values())
    return {"train": sorted(historical + adaptation, key=lambda row: row["id"]),
            "val": sorted(validation, key=lambda row: row["id"])}


def adaptation_annotations(root, rows, provenance):
    released = provenance.get("released_samples", [])
    approved = {sample["id"]: sample for sample in released}
    if len(approved) != len(released) or set(approved) != {row["id"] for row in rows}:
        raise ValueError("Package adaptation IDs differ from the released ledger")
    if not rows:
        return
    path = root / "adaptation.json"
    if sha(path) != provenance.get("adaptation_manifest_sha256"):
        raise ValueError("Package adaptation manifest checksum differs")
    catalog = {row["id"]: row for row in json.loads(path.read_bytes()) if row["id"] in approved}
    for row in rows:
        sample = approved[row["id"]]
        if (catalog.get(row["id"]) != row or row["file_sha256"] != sample["file_sha256"]
                or row["group"] != sample["group"]):
            raise ValueError("Package adaptation provenance differs")
        width, height = row["width"], row["height"]
        if type(width) is not int or type(height) is not int or min(width, height) <= 0:
            raise ValueError("Invalid adaptation image dimensions")
        counts = [0] * len(NAMES)
        for box in row["boxes"]:
            if (not isinstance(box, list) or len(box) != 5 or type(box[0]) is not int
                    or not 0 <= box[0] < len(NAMES) or not all(
                        type(value) in (int, float) and isfinite(value) for value in box[1:]
                    ) or not (0 <= box[1] < box[3] <= width and 0 <= box[2] < box[4] <= height)):
                raise ValueError("Invalid adaptation box or class")
            counts[box[0]] += 1
        if sample["class_boxes"] != counts:
            raise ValueError("Adaptation boxes differ from released ledger")


def package_inputs(root, cohorts, checkpoint, initializer_sha, destination, provenance):
    if (set(cohorts) != {"train", "val"}
            or any(row["partition"] not in ("train", "adaptation") for row in cohorts["train"])
            or any(row["partition"] != "train_val" for row in cohorts["val"])):
        raise ValueError("Package contains an unauthorized partition")
    for key in ("id", "decoded_sha256", "file_sha256"):
        values = [row[key] for rows in cohorts.values() for row in rows]
        if len(values) != len(set(values)):
            raise ValueError(f"Duplicate package source: {key}")
    all_rows = cohorts["train"] + cohorts["val"]
    groups = [{row["group"] for row in all_rows if row["partition"] == part}
              for part in ("train", "adaptation", "train_val")]
    if sum(map(len, groups)) != len(set().union(*groups)):
        raise ValueError("Package capture groups cross approved partitions")
    for partition in ("train", "adaptation", "train_val"):
        validate_paths([row for row in all_rows if row["partition"] == partition], partition)
    adaptation_annotations(root, [row for row in cohorts["train"] if row["partition"] == "adaptation"], provenance)
    if sha(checkpoint) != initializer_sha:
        raise ValueError("Initializer checkpoint SHA-256 differs")
    root = root.resolve()
    partial = destination.with_suffix(".partial")
    files, manifest, summary = {}, {}, {}

    def add(archive, name, body):
        files[name] = hashlib.sha256(body).hexdigest()
        archive.writestr(ZipInfo(name), body)

    try:
        with ZipFile(partial, "w", ZIP_STORED) as archive:
            add(archive, "data.yaml", json_bytes({**CONFIG, "val": "images/val"}))
            add(archive, "weights/initializer.pt", checkpoint.read_bytes())
            if files["weights/initializer.pt"] != initializer_sha:
                raise ValueError("Initializer changed while preparing package")
            for split, rows in cohorts.items():
                members = manifest[split] = []
                for row in rows:
                    image = Path(row["image"])
                    source = (root / image).resolve()
                    if not source.is_relative_to(root / "images" / row["partition"]):
                        raise ValueError("Image escapes approved partition")
                    output = f"images/{split}/{row['id']}{image.suffix}"
                    label = f"labels/{split}/{row['id']}.txt"
                    add(archive, output, source.read_bytes())
                    if files[output] != row["file_sha256"]:
                        raise ValueError(f"Image checksum differs: {row['id']}")
                    source_label = (root / "labels" / row["partition"] / f"{row['id']}.txt").resolve()
                    expected = label_text(row)
                    if row["partition"] != "adaptation" and (
                            not source_label.is_relative_to(root / "labels" / row["partition"])
                            or source_label.read_text(encoding="utf-8").splitlines() != expected.splitlines()):
                        raise ValueError(f"YOLO label differs: {row['id']}")
                    add(archive, label, expected.encode())
                    members.append({k: row[k] for k in ("id", "group", "partition", "decoded_sha256", "file_sha256")}
                                   | {"image": output, "label": label})
                boxes = Counter(box[0] for row in rows for box in row["boxes"])
                summary[split] = {"images": len(rows), "groups": len({row["group"] for row in rows}),
                                  "negative_images": sum(not row["boxes"] for row in rows),
                                  "class_boxes": [boxes[i] for i in range(len(NAMES))]}
            add(archive, "samples.json", json_bytes(manifest))
            metadata = {**provenance, "classes": NAMES, "coverage": summary,
                        "initializer_sha256": initializer_sha, "files": files}
            archive.writestr(ZipInfo("job.json"), json_bytes(metadata))
        partial.replace(destination)
        return {"sha256": sha(destination), "bytes": destination.stat().st_size, "coverage": summary,
                "samples_sha256": files["samples.json"]}
    finally:
        partial.unlink(missing_ok=True)

