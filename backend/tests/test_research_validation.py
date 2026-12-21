import json
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from texdrift.research_jobs import PROTOCOL, metadata_for
from texdrift.research_validation import counts, guardrails
from texdrift.training_data import NAMES


def test_promotion_uses_clean_target_and_both_cpu_guards():
    protocol = json.loads(PROTOCOL.read_bytes())
    incumbent = {"overall": {"map50_95": .2}, "negative_false_positive_rate": .05,
                 "per_class": {name: {"map50_95": .15, "operating_recall": .4} for name in NAMES}}
    candidate = deepcopy(incumbent)
    candidate["per_class"][NAMES[0]]["map50_95"] += .05
    timing = {"candidate": {"p95_ms": 110}, "incumbent": {"p95_ms": 100}}
    clean = {"incumbent": incumbent, "candidate": candidate}
    assert all(guardrails(clean, timing, True, protocol).values())
    timing["candidate"]["p95_ms"] = 121
    assert not guardrails(clean, timing, True, protocol)["cpu_p95"]
    timing = {"candidate": {"p95_ms": 501}, "incumbent": {"p95_ms": 490}}
    assert not guardrails(clean, timing, True, protocol)["cpu_p95"]
    candidate["per_class"][NAMES[3]]["operating_recall"] = .34
    assert not guardrails(clean, timing, True, protocol)["clean_supported_recall"]
    candidate["per_class"][NAMES[0]]["map50_95"] = .15
    assert not guardrails(clean, timing, True, protocol)["clean_target_macro_gain"]


def test_validation_keeps_ap_and_operating_confidence_distinct():
    cpu = json.loads(PROTOCOL.read_bytes())["cpu"]
    record = counts({"boxes": [[0, 0, 0, 10, 10]]},
                    np.array([[0, 0, 10, 10], [0, 0, 10, 10]]),
                    np.array([1, 0]), np.array([.7, .2]), cpu)
    assert record["tp"].tolist() == [[False] * 10, [True] * 10]
    assert record["operating"][0]["fn"] == 1
    assert record["operating"][1]["fp"] == 1
    negative = counts({"boxes": []}, np.array([[0, 0, 10, 10]]), np.array([1]), np.array([.7]), cpu)
    assert negative["negative_fp"] == 1


def test_result_requires_exact_separate_receipt_and_observed_gpu_duration():
    receipt = {"package_sha256": "zip", "contract_sha256": "contract", "execution_authorization_id": "owner",
               "resources": {"gpu_minutes": 10, "cpu_minutes": 6, "labels": 0}}
    job = SimpleNamespace(id="job", contract={"training": {"epochs": 20}, "parent": {"model_version": "1"},
                                             "initializer_sha256": "v1", "action": "FINE_TUNE"},
                          research_reservation=receipt, package={"samples_sha256": "frozen"})
    metadata = {
        "architecture": "yolo11n", "classes": NAMES, "origin": "external_gpu", "job_id": job.id,
        "recommendation_id": None, "initiation_mode": "operator_research", "package_sha256": "zip",
        "contract_sha256": "contract", "samples_sha256": "frozen", "config": job.contract["training"],
        "parent": job.contract["parent"], "initializer_sha256": "v1", "action": "FINE_TUNE",
        "reservation": receipt["resources"], "execution_authorization_id": "owner",
        "execution_receipt_sha256": "receipt", "duration_s": 150, "internal_validation_duration_s": 8,
        "gpu_workload_s": 165, "runtime": {
            "device": "Tesla T4", "versions": {"torch": "2.7.1+cu126", "torchvision": "0.22.1+cu126",
                                              "ultralytics": "8.3.161", "numpy": "2.2.6",
                                              "opencv-python": "4.11.0.86"},
        },
    }
    assert metadata_for(job, metadata, "receipt") == metadata
    with pytest.raises(ValueError, match="authorized receipt"):
        metadata_for(job, metadata, "fabricated")
    with pytest.raises(ValueError, match="include fit and standalone"):
        metadata_for(job, {**metadata, "gpu_workload_s": 140}, "receipt")
