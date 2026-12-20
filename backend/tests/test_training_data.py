from pathlib import Path
from zipfile import ZipFile

import pytest

from texdrift import training_data as data


def make_export(root, monkeypatch):
    expected = {}
    for split in ("train", "train_val"):
        (root / "images" / split).mkdir(parents=True)
        (root / "labels" / split).mkdir(parents=True)
        sample_id = ("a" if split == "train" else "b") * 24
        image = Path("images") / split / f"{sample_id}.jpg"
        (root / image).write_bytes(b"fixture")
        (root / "labels" / split / f"{sample_id}.txt").touch()
        manifest = root / f"{split}.json"
        manifest.write_bytes(data.json_bytes([{
            "id": sample_id, "group": split, "decoded_sha256": split, "partition": split,
            "image": image.as_posix(), "file_sha256": data.sha(root / image),
            "width": 4, "height": 4, "boxes": [],
        }]))
        expected[split] = (1, data.sha(manifest))
    monkeypatch.setattr(data, "FROZEN", expected)
    (root / "final_score.json").write_text("protected", encoding="utf-8")


def test_export_allowlist_and_negative_labels(tmp_path, monkeypatch):
    source = tmp_path / "source"
    make_export(source, monkeypatch)
    archive = tmp_path / "training.zip"
    data.export_bundle(source, archive)
    with ZipFile(archive) as bundle:
        assert not any("final" in name or "promotion" in name for name in bundle.namelist())
        assert len(bundle.namelist()) == 7
    data.unpack_bundle(archive, tmp_path / "verified")
    with ZipFile(archive, "a") as bundle:
        bundle.writestr("final_score.json", "protected")
    with pytest.raises(ValueError, match="Unexpected bundle files"):
        data.unpack_bundle(archive, tmp_path / "rejected")


def test_modified_frozen_manifest_is_rejected(tmp_path, monkeypatch):
    source = tmp_path / "source"
    make_export(source, monkeypatch)
    (source / "train.json").write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="checksum"):
        data.export_bundle(source, tmp_path / "rejected.zip")

