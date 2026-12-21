"""Execute the approved P6 acquisition follow-up once, without preparing or training a model."""
import json
from pathlib import Path
from uuid import NAMESPACE_URL, UUID, uuid5

from texdrift.adaptation_api import ReleaseRequest, adaptation_data, budgets, deployment, evaluate, policy, release_labels
from texdrift.db import Session
from texdrift.drift_api import config_for, refresh, revised_reference_fit
from texdrift.drift_engine import timestamp
from texdrift.replay_jobs import execute_replay
from texdrift.replay_logic import ReplayConfig, development_cohorts
from texdrift.replay_store import ReplaySession, development_manifest, now, transition
from texdrift.training_data import DATASET_ID, json_bytes, sha

PROTOCOL = Path("/tmp/texdrift-acquisition-followup.json")
LABELS = Path("/tmp/texdrift-acquisition-labels.json")
OUTPUT = Path("/models/p6-acquisition-followup-results.json")
PROTOCOL_SHA256 = "48a5f68845093334267f84962a8d13d469354c6649242d5ab0f13a74c34b5490"
REFERENCE = "2b0d2f14-fc48-48ae-aa01-088dd7f310cc"


def assert_frozen_configuration(protocol):
    live = policy()
    if (live["id"], live["version"], live["configuration_digest"]) != (
        protocol["adaptation_policy"], protocol["adaptation_version"], protocol["configuration_digest"]
    ):
        raise ValueError("Running P5 resource configuration differs from the approved protocol")


def stage_session(protocol, sid, first_ids):
    _, identity, rows = development_manifest(protocol["development_manifest_sha256"])
    _, holdout = development_cohorts(rows)
    inventory = {row["id"]: row for row in holdout}
    order = protocol["ordered_samples"]
    if len({entry["sample"] for entry in order}) != len(order) or len(order) != protocol["frontiers"][-1]:
        raise ValueError("Follow-up source list or frontier differs")
    for seq, entry in enumerate(order, 1):
        item = inventory[entry["sample"]]
        if (entry["sequence"] != seq or entry["sha256"] != item["file_sha256"] or entry["image"] != item["image"]
                or entry["transform"] is not None or entry["factor"] != 1):
            raise ValueError("Follow-up source metadata differs")
    with Session.begin() as db:
        if deployment(db, locked=True) != protocol["model"] or db.get(ReplaySession, sid):
            raise ValueError("Deployment differs or the one-shot follow-up already exists")
        ledger = adaptation_data(db, now())
        if ({item["id"] for item in ledger["released_samples"]} != set(first_ids)
                or any(budgets(db)["reserved"].values())):
            raise ValueError("Expected exactly the approved first batch and no resource reservations")
        reference = config_for(revised_reference_fit(db, REFERENCE))
        if reference["policy_id"] != protocol["monitor_policy"]:
            raise ValueError("Frozen monitoring policy differs")
        settings = ReplayConfig(scenario="stable", seed=protocol["seed"], count=len(order),
                                fps=protocol["fps"], label_delay=protocol["label_delay"]).model_dump()
        settings.update(dataset_id=DATASET_ID, manifest_sha256=identity, reference_fit=False, simulated=True,
                        expected_shift="none", intended_onset=None, shift_frames=0,
                        protocol_id=protocol["id"], protocol_sha256=PROTOCOL_SHA256,
                        evaluation_frontiers=protocol["frontiers"])
        session = ReplaySession(id=sid, status="created", position=0, plan=order, history=[],
                                config=settings, reference_id=REFERENCE)
        transition(session, "created")
        db.add(session)
        return ledger


def run_to(protocol, sid, frontier):
    with Session.begin() as db:
        if deployment(db, locked=True) != protocol["model"]:
            raise ValueError("Deployment changed during acquisition")
        job = db.get(ReplaySession, sid, with_for_update=True)
        if job.status not in {"created", "paused"} or job.position >= frontier:
            raise ValueError("Follow-up cannot repeat an evaluated frontier")
        token = str(uuid5(UUID(sid), str(frontier)))
        job.token = token
        transition(job, "queued")
    end = protocol["frontiers"][-1]
    execute_replay.run(sid, token, stop_at=frontier if frontier < end else None)
    with Session() as db:
        job = db.get(ReplaySession, sid)
        if (job.position, job.status) != (frontier, "complete" if frontier == end else "paused"):
            raise ValueError(f"Replay missed its predeclared frontier: {job.position}, {job.status}, {job.error}")
    report = refresh(UUID(sid))
    if report.get("policy_id") != protocol["monitor_policy"] or report["processed"] != frontier:
        raise ValueError("Monitoring report did not use the frozen decision frontier")
    decision = evaluate(UUID(sid))
    if decision["frontier"] != frontier or decision["model"] != protocol["model"] or decision["approval"]:
        raise ValueError("Decision does not match the frozen acquisition protocol")
    return decision, report


def persist(report):
    partial = OUTPUT.with_suffix(".partial")
    partial.write_bytes(json_bytes(report))
    partial.replace(OUTPUT)


def main():
    if OUTPUT.exists() or sha(PROTOCOL) != PROTOCOL_SHA256:
        raise ValueError("Follow-up already recorded or protocol hash differs")
    protocol = json.loads(PROTOCOL.read_bytes())
    if sha(LABELS) != protocol["label_plan_sha256"]:
        raise ValueError("Label plan hash differs")
    batches = json.loads(LABELS.read_bytes())["batches"]
    if len(batches) != 5 or any(len(set(batch["sample_ids"])) != 20 for batch in batches):
        raise ValueError("Unexpected batch count or size")
    assert_frozen_configuration(protocol)
    sid = str(uuid5(NAMESPACE_URL, protocol["id"]))
    first = stage_session(protocol, sid, batches[0]["sample_ids"])
    if refresh(UUID(sid)).get("policy_id") != protocol["monitor_policy"]:
        raise ValueError("Could not pin the frozen monitoring policy before replay")
    report = {"protocol_sha256": PROTOCOL_SHA256, "session_id": sid, "first_batch_ledger": first,
              "first_authorizing_decision_id": protocol["initial_decision_id"], "frontiers": [],
              "stop_reason": "follow-up began"}
    with OUTPUT.open("xb") as file:
        file.write(json_bytes(report))
    prior_ids = {protocol["initial_decision_id"]}
    for index, frontier in enumerate(protocol["frontiers"], 1):
        assert_frozen_configuration(protocol)
        decision, monitoring = run_to(protocol, sid, frontier)
        if decision["id"] in prior_ids:
            raise ValueError("A previously used decision cannot authorize a batch")
        prior_ids.add(decision["id"])
        visible = decision["evidence"]["adaptation"]
        expected_ids = {item for batch in batches[:index] for item in batch["sample_ids"]}
        if {s["id"] for s in visible["released_samples"]} != expected_ids:
            raise ValueError("As-of released ledger differs from the executed acquisition sequence")
        entry = {"decision": decision, "monitoring": monitoring, "next_grant": None}
        report["frontiers"].append(entry)
        report["stop_reason"] = f"frontier {frontier}: {decision['selected_action']}"
        persist(report)
        if decision["selected_action"] != "COLLECT_LABELS" or index == len(batches):
            break
        option = decision["options"]["COLLECT_LABELS"]
        if not option["eligible"] or option["estimate"]["resources"]["labels"] != 20:
            break
        entry["next_grant"] = {"batch": index + 1, "decision_id": decision["id"],
                               "sample_ids": batches[index]["sample_ids"], "status": "pending"}
        persist(report)
        receipt = release_labels(ReleaseRequest(**batches[index]))
        if receipt["new_releases"] != 20:
            raise ValueError("Grant ledger changed or batch already released")
        with Session() as db:
            ledger = adaptation_data(db, now())
        new_ids = set(batches[index]["sample_ids"])
        new = [sample for sample in ledger["released_samples"] if sample["id"] in new_ids]
        if len(new) != 20 or any(timestamp(sample["released_at"]) <= timestamp(decision["frontier_at"]) for sample in new):
            raise ValueError("New grants did not occur strictly after the authorizing frontier")
        entry["next_grant"].update(status="released", receipt=receipt, ledger=ledger)
        report["stop_reason"] = f"batch {index + 1} granted; no further recommendation yet"
        persist(report)
        print(f"Frame {frontier}: decision {decision['id']} authorized batch {index + 1}", flush=True)
    print(OUTPUT, report["stop_reason"], flush=True)


if __name__ == "__main__":
    main()

