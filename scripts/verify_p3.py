"""Exercise the live P3 worker using the currently active model and development images."""
import argparse
import json
import math
import time
from pathlib import Path
from urllib.request import Request, urlopen


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--origin", default="http://localhost:5174")
    parser.add_argument("--output", type=Path, default=Path("data/p3/live-verification.json"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh verification output path")

    def call(path, body=None, post=False):
        request = Request(args.origin + "/api/v1/" + path,
                          data=None if body is None else json.dumps(body).encode(),
                          method="POST" if post else "GET",
                          headers={"Content-Type": "application/json"})
        with urlopen(request, timeout=45) as response:
            return json.load(response)

    def wait_session(prefix, condition):
        deadline = time.monotonic() + 420
        while time.monotonic() < deadline:
            state = call(prefix)
            if state["status"] == "failed":
                raise RuntimeError(state["error"])
            if condition(state):
                return state
            time.sleep(1)
        raise TimeoutError(prefix)

    initial = call("models")
    assert initial["active_id"] and initial["generation"] == 1
    ref = call("replay/references", post=True)
    ref_path = "replay/sessions/" + ref["id"]
    call(ref_path + "/start", post=True)
    wait_session(ref_path, lambda r: r["status"] == "complete")
    baseline = next(r for r in call("replay/references") if r["id"] == ref["id"])
    assert baseline["provenance"]["count"] >= 100
    assert baseline["prediction"]["model_version"] == "1"
    runs, observed = {}, {}
    config = {"count": 24, "fps": 2, "seed": 42, "onset": 9, "label_delay": 3}
    for scenario in ("stable", "brightness_abrupt"):
        job = call("replay/sessions?reference_id=" + ref["id"], {**config, "scenario": scenario}, post=True)
        prefix = "replay/sessions/" + job["id"]
        call(prefix + "/start", post=True)
        if scenario == "stable":
            wait_session(prefix, lambda r: r["position"] >= 2)
            call(prefix + "/pause", post=True)
            stopped_at = call(prefix)["position"]
            time.sleep(1)
            assert call(prefix)["position"] == stopped_at
            call(prefix + "/resume", post=True)
        wait_session(prefix, lambda r: r["status"] == "complete")
        events = call(prefix + "/events?limit=217&include_embeddings=true")
        assert [e["sequence"] for e in events] == list(range(1, 25))
        assert all(e["logical_seconds"] == (e["sequence"] - 1) / 2 for e in events)
        assert all(e["model_id"] == initial["active_id"] and e["deployment_generation"] == 1 for e in events)
        assert all(e["encoder"] == baseline["visual"]["encoder"] and e["imgsz"] == 640 for e in events)
        assert all(len(e["embedding"]) == 576 and all(map(math.isfinite, e["embedding"])) for e in events)
        assert all(e["visual"]["centroid_distance"] is not None for e in events)
        assert all(e["performance"] is not None and e["label_release_sequence"] == e["sequence"] + 3
                   for e in events[:-3])
        assert all(e["performance"] is None and e["label_status"] == "pending" for e in events[-3:])
        assert all(e["signals"]["count"] or e["signals"]["mean_confidence"] is None for e in events)
        with urlopen(args.origin + "/api/v1/" + prefix + "/frames/9", timeout=45) as response:
            assert response.read(8) == b"\x89PNG\r\n\x1a\n"
        observed[scenario] = events
        runs[scenario] = {"id": job["id"], "performance": call(prefix + "/performance"),
                          "labels_released": len(events) - 3,
                          "boxes": sum(e["signals"]["count"] for e in events)}
    stable, changed = observed["stable"], observed["brightness_abrupt"]
    assert all(a["embedding"] == b["embedding"] for a, b in zip(stable[:8], changed[:8]))
    assert all(b["visual"]["brightness"] < a["visual"]["brightness"] for a, b in zip(stable[8:], changed[8:]))
    assert any(a["embedding"] != b["embedding"] for a, b in zip(stable[8:], changed[8:]))
    report = {"reference_id": ref["id"], "reference_count": baseline["provenance"]["count"],
              "encoder": baseline["visual"]["encoder"], "runs": runs,
              "unchanged_prefix_embeddings_identical": True,
              "brightness_shift_reproduced": True}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

