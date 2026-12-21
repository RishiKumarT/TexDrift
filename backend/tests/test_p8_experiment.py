import json

import pytest

from texdrift.p8_experiment import FROZEN, FROZEN_SHA256, cohort, periodic_attempts
from texdrift.training_data import sha


def test_frozen_protocol_blocks_scoring_before_decision_ledger(tmp_path):
    assert sha(FROZEN) == FROZEN_SHA256
    protocol = json.loads(FROZEN.read_bytes())
    with pytest.raises(ValueError, match="after the decision ledger"):
        cohort(tmp_path, "final_score", protocol)
    with pytest.raises(ValueError, match="after the decision ledger"):
        cohort(tmp_path, "promotion", protocol, decisions_complete=True)


def test_measured_periodic_workload_does_not_fit_horizon():
    protocol = json.loads(FROZEN.read_bytes())
    attempts = periodic_attempts(protocol, {"images": protocol["training_label_count"]}, 196)
    assert [item["frontier"] for item in attempts] == protocol["periodic_frames"]
    assert all(item["state"] == "blocked" for item in attempts)
    assert all(item["remaining_logical_s"] < item["reference_workload_s"] for item in attempts)

