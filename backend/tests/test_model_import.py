import json
from zipfile import ZipFile

import pytest

from texdrift import model_store
from texdrift.training_data import FROZEN, NAMES, sha
from texdrift.yolo_pipeline import RESULT_FILES


def test_import_checks_lineage_artifacts_and_class_mapping(tmp_path):
    for name in RESULT_FILES:
        (tmp_path / name).write_bytes(name.encode())
    metadata = {
        "architecture": "yolo11n", "classes": NAMES,
        "manifests": {split: digest for split, (_, digest) in FROZEN.items()},
        "runtime": {"device": "0"}, "origin": "external_gpu", "duration_s": 10,
        "config": {"imgsz": 640, "seed": 42, "smoke": False},
        "artifacts": {name: sha(tmp_path / name) for name in RESULT_FILES if name != "run.json"},
    }
    archive = tmp_path / "result.zip"

    def build():
        with ZipFile(archive, "w") as bundle:
            bundle.writestr("run.json", json.dumps(metadata))
            for name in RESULT_FILES:
                if name != "run.json":
                    bundle.write(tmp_path / name, name)

    build()
    assert model_store.read_results(archive, tmp_path / "valid") == metadata
    (tmp_path / "best.pt").write_bytes(b"modified")
    build()
    with pytest.raises(ValueError, match="checksum"):
        model_store.read_results(archive, tmp_path / "bad-hash")
    metadata["classes"] = list(reversed(NAMES))
    build()
    with pytest.raises(ValueError, match="class map"):
        model_store.read_results(archive, tmp_path / "bad-class-order")



def test_registration_logs_local_metrics_and_creates_version(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import mlflow

    for name in RESULT_FILES:
        (tmp_path / name).touch()
    actions = []
    client = SimpleNamespace(
        get_experiment_by_name=lambda name: SimpleNamespace(experiment_id="e1"),
        create_run=lambda *a, **kw: SimpleNamespace(info=SimpleNamespace(run_id="run1")),
        log_param=lambda *a, **kw: None,
        log_metric=lambda *a, **kw: actions.append(a),
        log_artifact=lambda *a, **kw: None,
        get_registered_model=lambda name: None,
        create_model_version=lambda name, source, **kw: SimpleNamespace(name=name, version="2"),
        set_terminated=lambda *a: actions.append(a),
    )
    monkeypatch.setattr(mlflow, "MlflowClient", lambda **kw: client)
    result = model_store.register_mlflow(
        "local-id", tmp_path, {"origin": "external_gpu", "config": {}},
        {"overall": {"map50": .25}, "per_class": {name: {"recall": .125} for name in NAMES}},
        "fixture-sha",
    )
    assert result == {"name": "TexDrift-YOLO11n", "version": "2", "run_id": "run1"}
    assert ("run1", "map50", .25) in actions
    assert ("run1", "FINISHED") in actions
