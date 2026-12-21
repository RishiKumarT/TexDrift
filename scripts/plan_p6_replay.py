"""Predeclare one paired development replay protocol without running inference."""
import argparse
import json
from collections import Counter
from pathlib import Path

from texdrift.adaptation_package import group_order
from texdrift.replay_logic import development_cohorts
from texdrift.training_data import json_bytes, sha

DEVELOPMENT_DIGEST = "5898c26430143d8e8fcd9e4aefe2327c9e6e43ad7d521acd123a968ac592c661"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.manifest.name != "development.json" or sha(args.manifest) != DEVELOPMENT_DIGEST:
        parser.error("Use only the verified frozen development manifest")
    rows = [{key: row[key] for key in ("id", "group", "image", "file_sha256", "partition")}
            for row in json.loads(args.manifest.read_bytes())]
    _, holdout = development_cohorts(rows)
    seed, onset = 6102, 25
    pool = list(group_order(holdout, seed))
    remaining = Counter(row["group"] for row in pool)
    prefix = []
    for row in pool:
        if remaining[row["group"]] > 1 and len(prefix) < onset - 1:
            prefix.append(row)
            remaining[row["group"]] -= 1
    prefix_ids = {row["id"] for row in prefix}
    order = prefix + list(group_order([row for row in pool if row["id"] not in prefix_ids], seed))
    if len(order) != 100 or len({row["group"] for row in order[onset - 1:96]}) != 10:
        parser.error("The frozen cohort does not meet predeclared audit group coverage")
    cases = {}
    for scenario in ("stable", "brightness_abrupt"):
        case = []
        for i, row in enumerate(order, 1):
            changed = scenario == "brightness_abrupt" and i >= onset
            case.append({"sequence": i, "sample": row["id"], "image": row["image"], "sha256": row["file_sha256"],
                         "logical_seconds": (i - 1) / 1.5, "transform": "brightness" if changed else None,
                         "factor": .55 if changed else 1.})
        cases[scenario] = case
    report = {"manifest_sha256": DEVELOPMENT_DIGEST, "seed": seed, "onset": onset, "label_delay": 3,
              "fps": 1.5, "sequence_frontier": 100, "plans": cases}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as file:
        file.write(json_bytes(report))


if __name__ == "__main__":
    main()

