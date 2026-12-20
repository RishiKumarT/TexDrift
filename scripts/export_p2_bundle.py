import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from texdrift.training_data import DATASET_ID, export_bundle, sha  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=Path("data/artifacts") / DATASET_ID)
    parser.add_argument("--output", type=Path, default=Path("data/p2/fabrid-v5-training.zip"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists; keep the exported bundle used by external runs or choose another path")
    export_bundle(args.source, args.output)
    print(f"{args.output}  {args.output.stat().st_size} bytes  SHA-256 {sha(args.output)}")


if __name__ == "__main__":
    main()

