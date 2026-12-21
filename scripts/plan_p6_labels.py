"""Build a blind, group-balanced proposal. Never releases labels."""
import argparse
import json
from pathlib import Path

from texdrift.adaptation_package import group_order
from texdrift.training_data import json_bytes, sha

ADAPTATION_DIGEST = "ca739c6d566087d8520d85e825d3b4c7ed7c52b0b038b1caa481e1d332fdd596"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.manifest.name != "adaptation.json" or sha(args.manifest) != ADAPTATION_DIGEST:
        parser.error("Use only the verified frozen adaptation manifest")
    source = json.loads(args.manifest.read_bytes())
    if len(source) != 247 or any(row["partition"] != "adaptation" for row in source):
        parser.error("Adaptation cohort differs")
    metadata = [{key: row[key] for key in ("id", "group", "file_sha256")} for row in source]
    ordered = list(group_order(metadata, 6101))[:100]
    proposal = {"state": "proposal_only", "selection_seed": 6101, "manifest_sha256": ADAPTATION_DIGEST,
                "cost": {"labels": len(ordered), "gpu_minutes": 0, "cpu_minutes": 0},
                "sample_count": len(ordered), "group_count": len({row["group"] for row in ordered}),
                "samples": ordered, "batches": [{"sample_ids": [r["id"] for r in ordered[i:i + 20]]}
                                                for i in range(0, len(ordered), 20)]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as file:
        file.write(json_bytes(proposal))


if __name__ == "__main__":
    main()

