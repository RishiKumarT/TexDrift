import csv
import json
import math
import os
from datetime import datetime
from pathlib import Path
from zipfile import ZipFile

from sqlalchemy import DateTime, ForeignKey, Integer, JSON, String
from sqlalchemy.orm import Mapped, mapped_column

from .db import Base
from .training_data import FROZEN, NAMES, sha
from .yolo_pipeline import RESULT_FILES

MODEL_ROOT = Path(os.getenv("MODEL_ROOT", "data/p2"))
MAX_RESULT_BYTES = 256 * 1024 * 1024


class TrainingRun(Base):
    __tablename__ = "training_runs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    status: Mapped[str] = mapped_column(String(24), nullable=False)
    origin: Mapped[str] = mapped_column(String(16), nullable=False)
    config: Mapped[dict] = mapped_column(JSON, nullable=False)
    evidence: Mapped[dict | None] = mapped_column(JSON)
    error: Mapped[str | None] = mapped_column(String(500))


class Deployment(Base):
    __tablename__ = "deployment"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    run_id: Mapped[str | None] = mapped_column(ForeignKey("training_runs.id"))
    generation: Mapped[int] = mapped_column(Integer, nullable=False)


class DeploymentChange(Base):
    __tablename__ = "deployment_history"

    generation: Mapped[int] = mapped_column(Integer, primary_key=True)
    previous_run_id: Mapped[str] = mapped_column(ForeignKey("training_runs.id"))
    run_id: Mapped[str] = mapped_column(ForeignKey("training_runs.id"))
    action: Mapped[str] = mapped_column(String(12))
    reason: Mapped[str] = mapped_column(String(500))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


def read_results(bundle, destination):
    """Extract an explicitly trusted owner run after structural and integrity checks."""
    with ZipFile(bundle) as archive:
        items = archive.infolist()
        if set(archive.namelist()) != set(RESULT_FILES) or len(items) != len(RESULT_FILES):
            raise ValueError("Result archive does not have the required artifact set")
        if sum(item.file_size for item in items) > MAX_RESULT_BYTES:
            raise ValueError("Expanded result archive exceeds the size limit")
        if archive.getinfo("run.json").file_size > 64 * 1024:
            raise ValueError("Result metadata exceeds the size limit")
        metadata = json.loads(archive.read("run.json"))
        if (metadata["classes"] != NAMES or metadata["architecture"] != "yolo11n"
                or metadata["manifests"] != {key: digest for key, (_, digest) in FROZEN.items()}):
            raise ValueError("Result architecture, class map or data lineage differs")
        if metadata["origin"] != "external_gpu" or metadata["runtime"]["device"] == "cpu":
            raise ValueError("Upload requires a genuine owner-controlled external GPU run")
        config = metadata["config"]
        if (config["imgsz"] not in (320, 640) or type(config["smoke"]) is not bool
                or config["seed"] != 42 or not math.isfinite(metadata["duration_s"])
                or metadata["duration_s"] <= 0):
            raise ValueError("Invalid external run configuration or duration")
        destination.mkdir(parents=True, exist_ok=False)
        for name in RESULT_FILES:
            path = destination / name
            path.write_bytes(archive.read(name))
            if name != "run.json" and sha(path) != metadata["artifacts"][name]:
                raise ValueError(f"Artifact checksum differs: {name}")
        return metadata


def epoch_history(run_dir):
    for path in (run_dir / "results.csv", run_dir / "fit" / "results.csv"):
        if path.is_file():
            with path.open(encoding="utf-8", newline="") as source:
                records = []
                for row in csv.DictReader(source):
                    record = {}
                    for key, value in row.items():
                        try:
                            number = float(value)
                        except (TypeError, ValueError):
                            continue
                        if key and math.isfinite(number):
                            record[key.strip()] = number
                    if "epoch" in record:
                        records.append(record)
                return records
    return []


def mlflow_attribution(run_id, metadata, research_contract=None):
    mode = metadata.get("initiation_mode", "policy")
    tags = {"texdrift.run_id": run_id, "origin": metadata["origin"], "texdrift.initiation_mode": mode}
    if mode == "operator_research":
        if (not research_contract or research_contract.get("execution_authorized") is not True
                or research_contract.get("initiation_mode") != mode
                or research_contract.get("job_id") != metadata.get("job_id")):
            raise ValueError("Research tracking requires the separately verified execution contract")
        tags.update({"texdrift.research_job_id": research_contract["job_id"], "texdrift.p8_policy_accounting": "exclude"})
        return "TexDrift exploratory adaptation", tags
    if research_contract:
        raise ValueError("Research provenance does not match run metadata")
    return "TexDrift baseline", tags


def register_mlflow(run_id, directory, metadata, metrics, checkpoint_sha, *, research_contract=None, validation_passed=True):
    from mlflow import MlflowClient
    from mlflow.exceptions import MlflowException

    experiment_name, tags = mlflow_attribution(run_id, metadata, research_contract)
    tags["texdrift.validation_status"] = "passed" if validation_passed else "rejected"
    client = MlflowClient(tracking_uri=os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    experiment = client.get_experiment_by_name(experiment_name)
    experiment_id = experiment.experiment_id if experiment else client.create_experiment(experiment_name)
    run = client.create_run(experiment_id, tags=tags)
    key = run.info.run_id
    try:
        for name, value in metadata["config"].items():
            client.log_param(key, name, value)
        client.log_param(key, "checkpoint_sha256", checkpoint_sha)
        for name, value in metrics["overall"].items():
            client.log_metric(key, name, value)
        for index, name in enumerate(NAMES):
            for metric, value in metrics["per_class"][name].items():
                client.log_metric(key, f"class_{index}.{metric}", value)
        for entry in epoch_history(directory):
            for metric, value in entry.items():
                if metric.startswith(("train/", "val/")):
                    client.log_metric(key, metric, value, step=int(entry["epoch"]))
        for name in RESULT_FILES:
            client.log_artifact(key, str(directory / name), "training")
        client.log_artifact(key, str(directory / "local-evaluation" / "metrics.json"), "verification")
        confusion = directory / "local-evaluation" / "validation" / "confusion_matrix.png"
        if confusion.is_file():
            client.log_artifact(key, str(confusion), "verification")
        try:
            client.get_registered_model("TexDrift-YOLO11n")
        except MlflowException as exc:
            if exc.error_code != "RESOURCE_DOES_NOT_EXIST":
                raise
            client.create_registered_model("TexDrift-YOLO11n")
        version = client.create_model_version("TexDrift-YOLO11n", f"runs:/{key}/training/best.pt",
                                              run_id=key, tags={"checkpoint_sha256": checkpoint_sha, **tags})
        client.set_terminated(key, "FINISHED")
        return {"name": version.name, "version": version.version, "run_id": key}
    except Exception:
        client.set_terminated(key, "FAILED")
        raise
