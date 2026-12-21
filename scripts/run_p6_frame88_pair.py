"""One-shot runner for the owner-approved frame-88 development replay pair."""
import json
from collections import defaultdict
from pathlib import Path
from time import perf_counter
from uuid import NAMESPACE_URL, UUID, uuid5

from sqlalchemy import select

from texdrift.adaptation_api import deployment, evaluate, policy
from texdrift.db import Session
from texdrift.drift_api import config_for, refresh, revised_reference_fit
from texdrift.drift_engine import timestamp
from texdrift.replay_jobs import execute_replay
from texdrift.replay_logic import ReplayConfig, development_cohorts
from texdrift.replay_store import ReplayEvent, ReplaySession, development_manifest, transition
from texdrift.training_data import DATASET_ID, json_bytes, sha

PLAN = Path("/tmp/texdrift-frame88.json")
RESULT = Path("/models/p6-frame88-results.json")
PLAN_SHA256 = "a960c33c881f0da6592665dac56158eea6a2bebd5e55b1d867e188cbaaeebe8e"
REFERENCE = "2b0d2f14-fc48-48ae-aa01-088dd7f310cc"
P5_CONFIG_SHA256 = "e00c82a7dfd2e31d43165dc67a133c4b78bb7c67b2277ad9847db8b58b8bd60a"


def create_pair(protocol, sessions):
    _, identity, source = development_manifest(protocol["manifest_sha256"])
    _, holdout = development_cohorts(source)
    inventory = {row["id"]: row for row in holdout}
    with Session.begin() as db:
        assert deployment(db, locked=True) == protocol["model"], "Active model differs from protocol"
        assert all(db.get(ReplaySession, sid) is None for sid in sessions.values()), "Pair already registered; do not rerun"
        reference = config_for(revised_reference_fit(db, REFERENCE))
        assert reference["policy_id"] == protocol["monitor_policy"] and reference["policy"] == "PageHinkley"
        current = policy()
        assert (current["id"], current["version"]) == (protocol["adaptation_policy"], protocol["adaptation_version"])
        assert current["configuration_digest"] == P5_CONFIG_SHA256, "P5 configuration differs from the approved run"
        for scenario, sid in sessions.items():
            plan = protocol["plans"][scenario]
            assert len(plan) == len({entry["sample"] for entry in plan}) == protocol["sequence_frontier"]
            for seq, entry in enumerate(plan, 1):
                sample = inventory[entry["sample"]]
                assert entry["sequence"] == seq
                assert entry["image"] == sample["image"] and entry["sha256"] == sample["file_sha256"]
            config = ReplayConfig(scenario=scenario, count=protocol["sequence_frontier"],
                                  seed=protocol["seed"], fps=protocol["fps"], label_delay=protocol["label_delay"],
                                  onset=protocol["onset"], factor=.55).model_dump()
            config.update(dataset_id=DATASET_ID, manifest_sha256=identity, reference_fit=False, simulated=True,
                          intended_onset=protocol["onset"] if scenario != "stable" else None,
                          expected_shift="input-photometric" if scenario != "stable" else "none",
                          shift_frames=64 if scenario != "stable" else 0, protocol_id=protocol["protocol_id"],
                          protocol_sha256=PLAN_SHA256)
            job = ReplaySession(id=sid, position=0, plan=plan, config=config, history=[], reference_id=REFERENCE)
            transition(job, "created")
            db.add(job)
    return inventory


def run_arm(protocol, sid, inventory):
    initial = refresh(UUID(sid))
    assert initial["policy_id"] == protocol["monitor_policy"] and initial["processed"] == 0
    with Session.begin() as db:
        assert deployment(db, locked=True) == protocol["model"]
        job = db.get(ReplaySession, sid, with_for_update=True)
        assert job.status == "created", "Arm was already started"
        job.token = str(uuid5(UUID(sid), "one-shot"))
        token = job.token
        transition(job, "queued")
    started = perf_counter()
    execute_replay.run(sid, token)
    elapsed = perf_counter() - started
    with Session() as db:
        job = db.get(ReplaySession, sid)
        assert (job.status, job.position) == ("complete", protocol["sequence_frontier"]), job.error
        assert deployment(db) == protocol["model"]
        events = list(db.scalars(select(ReplayEvent).where(ReplayEvent.session_id == sid).order_by(ReplayEvent.sequence)))
        assert all(all(event.observation[k] == protocol["model"][k] for k in
                       ("model_id", "model_version", "deployment_generation")) for event in events)
        cutoff = timestamp(events[-1].processed_at.isoformat())
        eligible = [{"sequence": row.sequence, "sample_id": job.plan[row.sequence - 1]["sample"],
                     "group": inventory[job.plan[row.sequence - 1]["sample"]]["group"],
                     "release_sequence": row.release_sequence, "released_at": row.released_at.isoformat(),
                     "performance": row.performance}
                    for row in events if row.released_at and row.release_sequence <= job.position
                    and timestamp(row.released_at.isoformat()) <= cutoff]
    drift = refresh(UUID(sid))
    assert drift["policy_id"] == protocol["monitor_policy"]
    released = [source for tick in drift["timeline"] for source in tick["released_sources"]]
    assert released == [item["sequence"] for item in eligible] == list(range(1, protocol["expected_release_sources"] + 1))
    blocks = [{"frame": tick["sequence"], **block} for tick in drift["timeline"]
              for block in tick.get("completed_audits", [])]
    assert [block["comparable_defects"] for block in blocks[-2:]] == protocol["expected_last_blocks"]
    assert len({item["group"] for item in eligible}) == protocol["expected_groups"]
    outcome = evaluate(UUID(sid))
    assert outcome["frontier"] == protocol["sequence_frontier"] and not outcome["approval"]
    assert not outcome["evidence"]["adaptation"]["released_samples"]
    assert evaluate(UUID(sid))["id"] == outcome["id"]
    return {"session_id": sid, "elapsed_s": elapsed, "eligible_audits": eligible,
            "blocks": blocks, "episodes": drift["episodes"], "decision": outcome}


def paired_losses(arms, onset):
    groups = defaultdict(lambda: {"stable_tp": 0, "shift_tp": 0, "defects": 0, "images": 0})
    for stable, shift in zip(arms["stable"]["eligible_audits"], arms["brightness_abrupt"]["eligible_audits"], strict=True):
        assert stable["sample_id"] == shift["sample_id"] and stable["sequence"] == shift["sequence"]
        if stable["sequence"] < onset:
            continue
        a, b = stable["performance"], shift["performance"]
        assert a["tp"] + a["fn"] == b["tp"] + b["fn"]
        group = groups[stable["group"]]
        group["stable_tp"] += a["tp"]
        group["shift_tp"] += b["tp"]
        group["defects"] += a["tp"] + a["fn"]
        group["images"] += 1
    total = {key: sum(row[key] for row in groups.values()) for key in ("stable_tp", "shift_tp", "defects", "images")}
    return {"total": total, "stable_recall": total["stable_tp"] / total["defects"],
            "shifted_recall": total["shift_tp"] / total["defects"],
            "additional_recall_loss": (total["stable_tp"] - total["shift_tp"]) / total["defects"],
            "groups": dict(groups)}


def main():
    assert not RESULT.exists(), "A result already exists; do not rerun"
    assert sha(PLAN) == PLAN_SHA256, "Protocol bytes differ from the frozen plan"
    protocol = json.loads(PLAN.read_bytes())
    sessions = {scenario: str(uuid5(NAMESPACE_URL, protocol["protocol_id"] + ":" + scenario))
                for scenario in protocol["run_order"]}
    inventory = create_pair(protocol, sessions)
    arms = {}
    # Keep each completed arm durable even if the other arm cannot finish.
    progress = RESULT.with_name("p6-frame88-progress.json")
    for scenario, sid in sessions.items():
        arms[scenario] = run_arm(protocol, sid, inventory)
        progress.write_bytes(json_bytes({"protocol_sha256": PLAN_SHA256, "arms": arms}))
        print(scenario, sid, arms[scenario]["decision"]["id"], flush=True)
    report = {"protocol_sha256": PLAN_SHA256, "model": protocol["model"], "arms": arms,
              "paired_post_onset": paired_losses(arms, protocol["onset"])}
    with RESULT.open("xb") as file:
        file.write(json_bytes(report))
    print(RESULT, flush=True)


if __name__ == "__main__":
    main()

