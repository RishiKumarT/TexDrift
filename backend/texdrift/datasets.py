import hashlib
import json
import logging
import math
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

LOGGER = logging.getLogger(__name__)
PARTITIONS = {
    "train": .38,
    "train_val": .13,
    "development": .08,
    "adaptation": .08,
    "promotion": .13,
    "final_replay": .07,
    "final_score": .13,
}
TRAINING_PARTITIONS = {"train", "train_val"}
SEALED_PARTITIONS = {"promotion", "final_replay", "final_score"}
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def within(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Path escapes its permitted root")
    return path


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def validate_box(class_id, coords, width, height):
    x1, y1, x2, y2 = coords
    if not all(math.isfinite(v) for v in coords):
        raise ValueError("non-finite bounding box")
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError("bounding box outside image or with nonpositive area")
    return [class_id, x1, y1, x2, y2]


def yolo_box(line, spec, width, height):
    class_token, *values = line.split()
    class_id = int(class_token)
    if not 0 <= class_id < len(spec.classes):
        raise ValueError("unknown class index")
    numbers = [float(value) for value in values]
    if spec.format == "yolo-polygon":
        if len(numbers) < 6 or len(numbers) % 2 or not all(0 <= v <= 1 for v in numbers):
            raise ValueError("invalid normalized polygon")
        xs, ys = numbers[::2], numbers[1::2]
        bounds = (min(xs), min(ys), max(xs), max(ys))
    else:
        x, y, w, h = numbers
        bounds = (x - w / 2, y - h / 2, x + w / 2, y + h / 2)
    # Remove only floating-point roundoff at exact image boundaries.
    x1, y1, x2, y2 = (round(value, 12) for value in bounds)
    return validate_box(class_id, (x1 * width, y1 * height, x2 * width, y2 * height), width, height)


def import_coco(root, files):
    if not files:
        raise ValueError("Provide at least one COCO JSON path")
    classes = []
    records = {}
    for name in files:
        source = within(root, name)
        data = json.loads(source.read_text(encoding="utf-8-sig"))
        mapping = {}
        for category in sorted(data["categories"], key=lambda item: item["id"]):
            label = category["name"]
            if category["id"] in mapping:
                raise ValueError("duplicate COCO category ID")
            if label not in classes:
                classes.append(label)
            mapping[category["id"]] = classes.index(label)
        images = {}
        for image in data["images"]:
            relative = image["file_name"]
            path = within(source.parent, relative)
            if not path.is_file():
                path = within(root, relative)
            if not path.is_relative_to(root) or path in records or image["id"] in images:
                raise ValueError("duplicate or out-of-root COCO image")
            group = image.get("specimen_id") or image.get("fabric_id") or image.get("group_id")
            records[path] = {"size": (image["width"], image["height"]), "boxes": [], "group": group}
            images[image["id"]] = records[path]
        for box in data["annotations"]:
            x, y, w, h = box["bbox"]
            images[box["image_id"]]["boxes"].append(
                (mapping[box["category_id"]], (x, y, x + w, y + h))
            )
    return classes, records


def yolo_label(root, image):
    parts = list(image.relative_to(root).parts)
    if "images" in parts:
        parts[parts.index("images")] = "labels"
        return within(root, Path(*parts).with_suffix(".txt"))
    return within(root, image.with_suffix(".txt"))


def fingerprints(image):
    rgb = image.convert("RGB")
    raw = hashlib.sha256(f"{rgb.width}x{rgb.height}:".encode())
    raw.update(rgb.tobytes())
    pixels = list(rgb.convert("L").resize((9, 8), Image.Resampling.LANCZOS).getdata())
    bits = sum(
        (pixels[y * 9 + x] > pixels[y * 9 + x + 1]) << (y * 8 + x)
        for y in range(8)
        for x in range(8)
    )
    return raw.hexdigest(), bits


def group_samples(samples):
    parents = list(range(len(samples)))

    def find(index):
        while index != parents[index]:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def join(left, right):
        a, b = sorted((find(left), find(right)))
        parents[b] = a

    declared, exact, bands = {}, {}, defaultdict(list)
    near_matches = 0
    for index, sample in enumerate(samples):
        if sample["declared_group"]:
            join(index, declared.setdefault(sample["declared_group"], index))
        original = exact.setdefault(sample["decoded_sha256"], index)
        join(index, original)
        # Five bands guarantee at least one common band for Hamming distance <= 4.
        candidates = set()
        for offset in (0, 13, 26, 39, 52):
            key = (offset, (sample["dhash"] >> offset) & 8191)
            candidates.update(bands[key])
            bands[key].append(index)
        for prior in sorted(candidates):
            if samples[prior]["decoded_sha256"] == sample["decoded_sha256"]:
                continue
            if (sample["dhash"] ^ samples[prior]["dhash"]).bit_count() <= 4:
                near_matches += 1
                join(index, prior)
    for index, sample in enumerate(samples):
        sample["group"] = samples[find(index)]["id"]
    return len(samples) - len(exact), near_matches


def split_samples(samples, seed):
    groups = defaultdict(list)
    for sample in samples:
        groups[sample["group"]].append(sample)
    if len(groups) < len(PARTITIONS):
        raise ValueError("Too few distinct groups for all partitions")
    # Count class-positive groups alongside images so bursts cannot substitute for independent groups.
    vectors = {
        group: Counter({-1: len(rows)})
        + Counter(c for row in rows for c in ({box[0] for box in row["boxes"]} or {-2}))
        + Counter({("groups", c): 1 for row in rows for c in ({box[0] for box in row["boxes"]} or {-2})})
        for group, rows in groups.items()
    }
    totals = sum(vectors.values(), Counter())
    rng = random.Random(seed)
    order = sorted(groups)
    rng.shuffle(order)
    order.sort(key=lambda g: (min(totals[c] for c in vectors[g]), -len(groups[g])))
    assigned = {partition: Counter() for partition in PARTITIONS}
    occupied = set()
    for index, group in enumerate(order):
        vector = vectors[group]

        def loss(partition):
            return sum(
                ((assigned[partition][c] + n - PARTITIONS[partition] * totals[c]) ** 2
                 - (assigned[partition][c] - PARTITIONS[partition] * totals[c]) ** 2)
                / (totals[c] * PARTITIONS[partition])
                for c, n in vector.items()
            )

        choices = PARTITIONS
        missing = set(PARTITIONS) - occupied
        if len(order) - index == len(missing):
            choices = [key for key in PARTITIONS if key in missing]
        partition = min(choices, key=loss)
        occupied.add(partition)
        assigned[partition].update(vector)
        for sample in groups[group]:
            sample["partition"] = partition
    verify_split(samples)


def verify_split(samples):
    seen = {}
    for sample in samples:
        for key in ("group", "decoded_sha256"):
            identity = (key, sample[key])
            if seen.setdefault(identity, sample["partition"]) != sample["partition"]:
                raise ValueError("Related sample crosses partitions")


def summarize(samples, classes):
    boxes = Counter(box[0] for sample in samples for box in sample["boxes"])
    return {
        "images": len(samples),
        "groups": len({sample["group"] for sample in samples}),
        "negatives": sum(not sample["boxes"] for sample in samples),
        "resolutions": dict(Counter(f'{row["width"]}x{row["height"]}' for row in samples)),
        "classes": [
            {
                "name": name,
                "instances": boxes[index],
                "positive_images": sum(any(box[0] == index for box in row["boxes"]) for row in samples),
                "positive_groups": len({
                    row["group"] for row in samples if any(box[0] == index for box in row["boxes"])
                }),
            }
            for index, name in enumerate(classes)
        ],
    }


def audit(spec, inbox):
    root = within(inbox, spec.directory)
    if not root.is_dir():
        raise ValueError("Dataset directory does not exist in the inbox")
    classes, records = (
        import_coco(root, spec.coco_files) if spec.format == "coco" else (spec.classes, {})
    )
    if not classes or len(set(classes)) != len(classes) or any(not name.strip() for name in classes):
        raise ValueError("Class names must be nonempty and unique")
    declared_groups = (
        json.loads(within(root, spec.groups_file).read_text(encoding="utf-8-sig"))
        if spec.groups_file else {}
    )
    local = sorted(path for path in root.rglob("*") if path.suffix.lower() in IMAGE_TYPES and path.is_file())
    if not local and not records:
        raise ValueError("No images found")
    errors = Counter()
    examples = []
    samples = []
    used_labels = set()

    def issue(code, name, exc):
        errors[code] += 1
        if len(examples) < 50:
            examples.append({"code": code, "file": name, "detail": str(exc)})

    for path in sorted(set(local) | set(records)):
        name = path.relative_to(root).as_posix()
        try:
            with Image.open(within(root, name)) as image:
                image.load()
                width, height = image.size
                if image.getexif().get(274, 1) != 1:
                    raise ValueError("EXIF orientation must be normalized with annotations before import")
                decoded, perceptual = fingerprints(image)
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            issue("missing_image" if not path.is_file() else "unreadable_image", name, exc)
            continue
        boxes = []
        group = declared_groups.get(name)
        if spec.format == "coco":
            entry = records.get(path)
            if entry is None:
                issue("missing_annotation", name, "Image absent from supplied COCO files")
                continue
            if entry["size"] != (width, height):
                issue("dimension_mismatch", name, "COCO dimensions differ from decoded image")
                continue
            group = group if group is not None else entry["group"]
            annotations = entry["boxes"]
        else:
            label = yolo_label(root, path)
            if label.is_file():
                used_labels.add(label)
                annotations = label.read_text(encoding="utf-8-sig").splitlines()
            elif spec.unlabeled_are_negative:
                annotations = []
            else:
                issue("missing_annotation", name, "Missing label file. Confirm negatives explicitly.")
                continue
        for annotation in annotations:
            try:
                if spec.format == "coco":
                    category, coords = annotation
                    boxes.append(validate_box(category, coords, width, height))
                elif annotation.strip():
                    boxes.append(yolo_box(annotation, spec, width, height))
            except ValueError as exc:
                issue("invalid_box", name, exc)
        samples.append({
            "id": hashlib.sha256(name.encode()).hexdigest()[:24],
            "source": name,
            "width": width,
            "height": height,
            "file_sha256": digest(path),
            "decoded_sha256": decoded,
            "dhash": perceptual,
            "declared_group": str(group) if group is not None else None,
            "boxes": boxes,
        })

    if spec.format != "coco":
        for label in root.rglob("*.txt"):
            if "labels" in label.relative_to(root).parts and label.resolve() not in used_labels:
                issue("orphan_label", label.relative_to(root).as_posix(), "No matching image")
    exact, near = group_samples(samples)
    unique = {}
    for sample in samples:
        original = unique.setdefault(sample["decoded_sha256"], sample)
        if original is not sample and sorted(original["boxes"]) != sorted(sample["boxes"]):
            issue("duplicate_label_conflict", sample["source"], "Exact duplicate has different labels")
    archive = None
    if spec.archive:
        path = within(inbox, spec.archive)
        archive = {"bytes": path.stat().st_size, "sha256": digest(path)}
    report = {
        "archive": archive,
        "discovered_images": len(set(local) | set(records)),
        "source": summarize(samples, classes),
        "exact_duplicates": exact,
        "near_duplicate_pairs": near,
        "declared_group_images": sum(row["declared_group"] is not None for row in samples),
        "errors": dict(errors),
        "issue_examples": examples,
        "split": {"seed": spec.seed, "weights": PARTITIONS, "algorithm": "group-stratified-v2"},
    }
    return root, classes, list(unique.values()), report


def export_yolo(destination, classes, samples):
    names = dict(enumerate(classes))
    # JSON is valid YAML; Ultralytics resolves paths from the YAML file directory.
    write_json(destination / "data.yaml", {"train": "images/train", "val": "images/train_val", "names": names})
    for partition in TRAINING_PARTITIONS:
        (destination / "labels" / partition).mkdir(parents=True, exist_ok=True)
    for row in samples:
        if row["partition"] not in TRAINING_PARTITIONS:
            continue
        partition = row["partition"]
        w, h = row["width"], row["height"]
        lines = [
            f"{cls} {(x1+x2)/2/w:.9f} {(y1+y2)/2/h:.9f} {(x2-x1)/w:.9f} {(y2-y1)/h:.9f}"
            for cls, x1, y1, x2, y2 in row["boxes"]
        ]
        (destination / "labels" / partition / f'{row["id"]}.txt').write_text("\n".join(lines), encoding="utf-8")


def materialize(spec, inbox, public, sealed):
    root, classes, samples, report = audit(spec, inbox)
    if report["errors"]:
        return report
    try:
        split_samples(samples, spec.seed)
    except ValueError as exc:
        report["errors"]["split"] = 1
        report["issue_examples"].append({"code": "split", "detail": str(exc)})
        return report
    report["partitions"] = {
        key: summarize([row for row in samples if row["partition"] == key], classes)
        for key in PARTITIONS
    }
    unsupported = [
        f'{key}/{entry["name"]}'
        for key in ("train", "train_val", "promotion", "final_score")
        for entry in report["partitions"][key]["classes"]
        if entry["positive_groups"] < spec.min_class_groups
    ]
    report["insufficient_support"] = unsupported
    if unsupported:
        report["errors"]["insufficient_class_groups"] = len(unsupported)
        return report
    for base in (public, sealed):
        base.mkdir(parents=True, exist_ok=True)
    for partition in PARTITIONS:
        rows = [row for row in samples if row["partition"] == partition]
        destination = sealed if partition in SEALED_PARTITIONS else public
        for row in rows:
            suffix = Path(row["source"]).suffix.lower()
            relative = Path("images", partition, row["id"] + suffix)
            path = destination / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(within(root, row["source"]), path)
            if digest(path) != row["file_sha256"]:
                raise ValueError("Source image changed during import")
            row["image"] = relative.as_posix()
        manifest = destination / f"{partition}.json"
        write_json(manifest, rows)
        report["partitions"][partition]["manifest_sha256"] = digest(manifest)
    export_yolo(public, classes, samples)
    write_json(public / "class_names.json", classes)
    LOGGER.info("materialized dataset with %s unique images", len(samples))
    return report
