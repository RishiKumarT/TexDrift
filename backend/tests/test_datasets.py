import json
import random

import pytest
from PIL import Image

from texdrift.datasets import audit, materialize, split_samples, verify_split, yolo_box
from texdrift.schemas import ImportSpec


def spec(**fields):
    return ImportSpec.model_validate({
        "name": "Fixture", "version": "test", "source": "https://example.com/dataset",
        "license": "test fixture", "directory": "fixture", "format": "coco",
        "coco_files": ["annotations.json"], "min_class_groups": 1,
        **fields,
    })


def coco_fixture(root, count):
    root.mkdir()
    rng = random.Random(17)
    images, boxes = [], []
    for index in range(count):
        filename = f"{index}.png"
        Image.frombytes("L", (12, 12), rng.randbytes(144)).save(root / filename)
        images.append({
            "id": index, "file_name": filename, "width": 12, "height": 12,
            "specimen_id": f"fabric-{index // 2}",
        })
        if index % 2 == 0:
            boxes.append({"id": index, "image_id": index, "category_id": 19, "bbox": [1, 2, 6, 7]})
    data = {"images": images, "annotations": boxes, "categories": [{"id": 19, "name": "hole"}]}
    (root / "annotations.json").write_text(json.dumps(data), encoding="utf-8")
    return data


def test_yolo_polygon_conversion_and_invalid_boxes():
    polygon = spec(format="yolo-polygon", classes=["hole"])
    assert yolo_box("0 .1 .2 .4 .2 .2 .5", polygon, 100, 100) == [0, 10, 20, 40, 50]
    boxes = spec(format="yolo-box", classes=["hole"])
    assert yolo_box("0 .5 .5 1 1", boxes, 10, 20) == [0, 0, 0, 10, 20]
    for line in ("0 nan .5 .1 .2", "0 0 .5 .1 .2", "0 .5 .5 0 .1", "1 .5 .5 .2 .2"):
        with pytest.raises(ValueError):
            yolo_box(line, boxes, 10, 20)


def test_audit_reports_missing_corrupt_and_bad_boxes(tmp_path):
    folder = tmp_path / "fixture"
    data = coco_fixture(folder, 6)
    (folder / "0.png").unlink()
    (folder / "1.png").write_bytes(b"not an image")
    data["annotations"][1]["bbox"] = [4, 1, 10, 2]
    (folder / "annotations.json").write_text(json.dumps(data), encoding="utf-8")
    _, classes, _, report = audit(spec(), tmp_path)
    assert classes == ["hole"]
    assert report["errors"] == {"missing_image": 1, "unreadable_image": 1, "invalid_box": 1}


def test_partition_is_seeded_and_groups_do_not_leak():
    rows = [
        {"id": str(i), "group": str(i // 2), "decoded_sha256": str(i),
         "boxes": [[i % 3, 1, 1, 2, 2]] if i % 4 else []}
        for i in range(160)
    ]
    split_samples(rows, 42)
    duplicate = [dict(row) for row in reversed(rows)]
    split_samples(duplicate, 42)
    assert {row["id"]: row["partition"] for row in rows} == {
        row["id"]: row["partition"] for row in duplicate
    }
    assert len({row["partition"] for row in rows}) == 7
    rows[1]["partition"] = "final_score" if rows[0]["partition"] != "final_score" else "train"
    with pytest.raises(ValueError, match="crosses"):
        verify_split(rows)


def test_materialize_seals_evaluation_and_exports_yolo(tmp_path):
    coco_fixture(tmp_path / "fixture", 100)
    public, sealed = tmp_path / "public", tmp_path / "sealed"
    report = materialize(spec(), tmp_path, public, sealed)
    assert not report["errors"]
    assert report["source"]["negatives"] == 50
    assert report["source"]["classes"][0]["instances"] == 50
    assert report["declared_group_images"] == 100
    assert (sealed / "promotion.json").is_file()
    assert (sealed / "final_score.json").is_file()
    assert not (public / "final_score.json").exists()
    assert not (public / "final_replay.json").exists()
    configuration = json.loads((public / "data.yaml").read_text())
    assert configuration["train"] == "images/train"
    labels = list((public / "labels/train").glob("*.txt"))
    assert len(labels) == report["partitions"]["train"]["images"]
    assert any("0 0.333333333 0.458333333 0.500000000 0.583333333" in path.read_text() for path in labels)


def test_exact_duplicates_with_conflicting_labels_fail(tmp_path):
    folder = tmp_path / "fixture"
    coco_fixture(folder, 4)
    (folder / "1.png").write_bytes((folder / "0.png").read_bytes())
    _, _, _, report = audit(spec(), tmp_path)
    assert report["exact_duplicates"] == 1
    assert report["errors"]["duplicate_label_conflict"] == 1
