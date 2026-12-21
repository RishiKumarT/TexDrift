"""Deterministic, observation-only drift analysis using River."""
from collections import deque
from datetime import datetime
from hashlib import sha256
from math import isfinite

import numpy as np
from river import drift
from river import __version__ as river_version

from .training_data import json_bytes

SIGNALS = {
    "embedding_distance": ("visual", .012),
    "brightness": ("visual", .06),
    "defect_presence": ("prediction", .20),
    "class_distance": ("prediction", .16),
    "confidence_distance": ("prediction", .14),
    "miss_fraction": ("performance", .15),
}
ONE_SIDED = {"embedding_distance", "class_distance", "confidence_distance", "miss_fraction"}
PROFILES = {"sensitive": {"adwin_delta": .02, "ph_threshold": 2.0},
            "conservative": {"adwin_delta": .002, "ph_threshold": 4.0}}
ALGORITHMS = ("ADWIN", "PageHinkley")
BINS = np.linspace(0, 1, 11)
HISTORY = 16
CHECK_EVERY = 4
WARMUP = 12


def digest(value):
    return sha256(json_bytes(value)).hexdigest()


def valid(value):
    return isinstance(value, (float, int)) and isfinite(value)


def distance(p, q):
    p, q = np.asarray(p, dtype=float) + .5, np.asarray(q, dtype=float) + .5
    p, q = p / p.sum(), q / q.sum()
    m = (p + q) / 2
    return float(np.sqrt(max(0., .5 * (np.sum(p * np.log2(p / m)) + np.sum(q * np.log2(q / m))))))


def class_confidence(window, reference):
    counts = np.sum([r["signals"]["class_counts"] for r in window], axis=0)
    scores = [score for row in window for score in row["signals"]["confidence"] if valid(score)]
    if len(scores) < 8:
        return None, None
    return distance(counts, reference["class_counts"]), distance(
        np.histogram(scores, bins=BINS)[0], reference["confidence_histogram"]
    )


def scalar_values(row, centroid, window, pred_reference):
    visual = row["visual"]
    return {
        "embedding_distance": float(np.clip((1 - np.dot(row["embedding"], centroid)) / 2, 0, 1)),
        "brightness": visual["brightness"],
        "defect_presence": int(row["signals"]["present"]),
        **dict(zip(("class_distance", "confidence_distance"), class_confidence(window, pred_reference))),
    }


def counts(labels):
    totals = {key: sum(row[key] for row in labels) for key in ("tp", "fp", "fn")}
    totals.update(images=len(labels), defects=totals["tp"] + totals["fn"])
    for key, den in (("precision", totals["tp"] + totals["fp"]), ("recall", totals["defects"])):
        totals[key] = totals["tp"] / den if den else None
    return totals


def parameters(samples, floor):
    values = [float(value) for value in samples if valid(value)]
    center = float(np.mean(values)) if values else None
    median = float(np.median(values)) if values else None
    mad = float(np.median(np.abs(np.asarray(values) - median))) if values else 0.
    return {"center": center, "median": median, "scale": max(1.4826 * mad, floor / 2),
            "floor": floor, "n": len(values), "prime": values[-32:],
            "p10_p90": np.quantile(values, [.1, .9]).tolist() if values else None}


def fit(reference, events):
    """Reference fit is confined to the persisted, stable P3 cohort."""
    visual, prediction = reference["visual"], reference["prediction"]
    rows = [event["observation"] for event in events]
    if len(rows) != reference["provenance"]["count"] or not rows:
        raise ValueError("Reference event count differs")
    centroid = np.asarray(visual["centroid"], dtype=float)
    mean = np.asarray([row["embedding"] for row in rows]).mean(axis=0)
    if not np.allclose(mean / np.linalg.norm(mean), centroid, atol=1e-9):
        raise ValueError("Reference centroid does not match frozen observations")
    window = deque(maxlen=HISTORY)
    samples = {key: [] for key in SIGNALS}
    for row in rows:
        if row["encoder"] != visual["encoder"] or any(
            row[key] != prediction[key] for key in ("model_id", "model_version", "deployment_generation", "imgsz")
        ):
            raise ValueError("Reference identity differs from the reference observations")
        window.append(row)
        for key, value in scalar_values(row, centroid, window, prediction).items():
            if key not in {"class_distance", "confidence_distance"} or len(window) == HISTORY:
                samples[key].append(value)
    histogram = np.histogram([s for row in rows for s in row["signals"]["confidence"]], bins=BINS)[0].tolist()
    totals = np.asarray([row["signals"]["class_counts"] for row in rows]).sum(axis=0).tolist()
    if histogram != prediction["confidence_histogram"] or totals != prediction["class_counts"]:
        raise ValueError("Reference prediction histograms differ")
    released = [e["performance"] for e in events if e["released_at"] and e["performance"] is not None]
    samples["miss_fraction"] = [label["miss_fraction"] for label in released]
    model_keys = ("model_id", "model_version", "deployment_generation", "imgsz")
    return {"reference_id": reference["id"], "manifest_sha256": reference["provenance"]["manifest_sha256"],
            "encoder": visual["encoder"], "centroid": centroid.tolist(),
            "prediction": {key: prediction[key] for key in [*model_keys, "class_counts", "confidence_histogram"]},
            "performance": counts(released), "parameters": {
                key: parameters(samples[key], SIGNALS[key][1]) for key in SIGNALS
            }}


def normal(value, stats):
    return float(np.clip(.5 + (value - stats["median"]) / (8 * stats["scale"]), 0., 1.))


def detector(algorithm, key, profile):
    if algorithm == "ADWIN":
        return drift.ADWIN(delta=PROFILES[profile]["adwin_delta"], clock=1, min_window_length=5, grace_period=10)
    return drift.PageHinkley(min_instances=12, delta=.005, threshold=PROFILES[profile]["ph_threshold"],
                             alpha=.999, mode="up" if key in ONE_SIDED else "both")


class Channel:
    def __init__(self, algorithm, key, profile, stats):
        self.algorithm = algorithm
        self.stats = stats
        self.enabled = stats["n"] >= 12
        self.detector = detector(algorithm, key, profile)
        self.recent = deque(maxlen=8)
        self.checks = deque(maxlen=3)
        self.last_alarm = None
        self.number = 0
        for value in stats["prime"] if self.enabled else ():
            self.detector.update(normal(value, stats))

    def update(self, value, sequence):
        if not self.enabled or not valid(value):
            return None
        self.number += 1
        self.recent.append(value)
        self.detector.update(normal(value, self.stats))
        if not self.detector.drift_detected:
            return None
        self.last_alarm = sequence
        alarm = {"sequence": sequence, "value": value, "algorithm": self.algorithm}
        if self.algorithm == "ADWIN":
            alarm.update(width=float(self.detector.width), variance=float(self.detector.variance),
                         mean=float(self.detector.estimation))
        return alarm

    def check(self, key, sequence, supported):
        if not supported or len(self.recent) < 4:
            self.checks.append(0)
            return None
        stats = self.stats
        avg = float(np.mean(self.recent))
        effect = avg - stats["center"]
        direction = (1 if effect >= stats["floor"] else
                     -1 if effect <= -stats["floor"] and key not in ONE_SIDED else 0)
        self.checks.append(direction)
        recent_alarm = self.last_alarm is not None and 0 <= sequence - self.last_alarm <= 12
        return {"signal": key, "reference_mean": stats["center"], "recent_mean": avg,
                "effect": effect, "floor": stats["floor"], "effect_in_floors": abs(effect) / stats["floor"],
                "direction": direction, "persistence": self.checks.count(direction) if direction else 0,
                "reference_p10_p90": stats.get("p10_p90"),
                "recent_p10_p90": np.quantile(self.recent, [.1, .9]).tolist(),
                "alarm_sequence": self.last_alarm if recent_alarm else None}


def analyze(events, reference, *, session_id, profile="sensitive", policy="PageHinkley"):
    if policy not in ALGORITHMS or profile not in PROFILES:
        raise ValueError("Unknown detector profile or policy")

    def channel(algorithm, key):
        return Channel(algorithm, key, profile, reference["parameters"][key])

    channels = {algorithm: {key: channel(algorithm, key) for key in SIGNALS} for algorithm in ALGORITHMS}
    alarms, episodes, timeline = [], [], []
    families = ("visual", "prediction", "performance")
    open_episodes = {}
    window, audit = deque(maxlen=HISTORY), deque(maxlen=16)
    reference_prediction = reference["prediction"]
    prior_model = None
    next_label = 0
    last_positive_label = None
    for index, event in enumerate(events):
        seq = index + 1
        row = event["observation"]
        if seq != event["sequence"] or row["encoder"] != reference["encoder"]:
            raise ValueError("Monitoring requires contiguous observations from the frozen encoder")
        attribution = {key: row[key] for key in ("model_id", "model_version", "deployment_generation", "imgsz")}
        model_ready = all(reference_prediction[key] == value for key, value in attribution.items())
        if prior_model != attribution:
            if prior_model is not None:
                for key in list(open_episodes):
                    if key[1] != "visual":
                        open_episodes.pop(key).update(
                            state="RESOLVED", closed_at_sequence=seq, resolution="deployment_changed"
                        )
                for a in ALGORITHMS:
                    for key in SIGNALS:
                        if SIGNALS[key][0] != "visual":
                            channels[a][key] = channel(a, key)
            window.clear()
            audit.clear()
            last_positive_label = None
            prior_model = attribution
        window.append(row)
        values = scalar_values(row, reference["centroid"], window, reference_prediction)
        for key in ("class_distance", "confidence_distance", "defect_presence"):
            if not model_ready or (key != "defect_presence" and len(window) < HISTORY):
                values[key] = None
        values = {key: value if valid(value) else None for key, value in values.items()}
        observed = {"miss_fraction": None}
        released_now = []
        frontier = event["processed_at"]
        # P3 labels commit after the frame's processing timestamp. Wait until the
        # next observable frontier when that commit is later than this timestamp.
        while next_label <= index:
            item = events[next_label]
            if (item["label_release_sequence"] > seq or not item["released_at"]
                    or timestamp(item["released_at"]) > timestamp(frontier)):
                break
            next_label += 1
            if item["performance"] is not None and model_ready and all(
                item["observation"][key] == val for key, val in attribution.items()
            ):
                label = item["performance"]
                audit.append(label)
                released_now.append((item["sequence"], label))
                if valid(label["miss_fraction"]):
                    observed["miss_fraction"] = label["miss_fraction"]
                    last_positive_label = seq
        current = counts(audit)
        baseline = reference["performance"]
        loss = (baseline["recall"] - current["recall"]
                if current["recall"] is not None and baseline["recall"] is not None else None)
        supported_loss = (loss is not None and current["images"] >= 12 and current["defects"] >= 15
                          and baseline["defects"] >= 15 and loss >= .15)
        current_support = {**current, "recall_loss": loss, "supported_loss": supported_loss}

        def update(algorithm, key, value, source=None):
            alarm = channels[algorithm][key].update(value, seq)
            if alarm:
                alarms.append({**alarm, "signal": key, "source_sequence": source or seq, **attribution})

        for algorithm in ALGORITHMS:
            for key, value in values.items():
                update(algorithm, key, value)
            for source, label in released_now:
                update(algorithm, "miss_fraction", label["miss_fraction"], source)

        states = {}
        evidence = {}
        checked = seq >= WARMUP and seq % CHECK_EVERY == 0
        for algorithm in ALGORITHMS:
            for family in families:
                key = (algorithm, family)
                episode = open_episodes.get(key)
                if checked:
                    measures = [channels[algorithm][name].check(
                        name, seq, last_positive_label is not None and seq - last_positive_label < CHECK_EVERY
                        if family == "performance" else values[name] is not None
                    ) for name, (kind, _) in SIGNALS.items() if kind == family]
                    measures = [measure for measure in measures if measure is not None]
                    evidence[f"{algorithm}:{family}"] = measures
                    qualifying = [m for m in measures if m["direction"] and m["persistence"] >= 2
                                  and m["alarm_sequence"] is not None]
                    if family == "performance" and not supported_loss:
                        qualifying = []
                    if qualifying and episode is None:
                        affected = {m["signal"] for m in qualifying}
                        lead_in = next((
                            t["sequence"] for t in reversed(timeline)
                            if affected.issubset({m["signal"] for m in t["evidence"].get(f"{algorithm}:{family}", [])
                                                  if not m["direction"]})
                        ), max(1, seq - 8))
                        severity = max(m["effect_in_floors"] for m in qualifying)
                        episode = {
                            "id": f"{session_id}:{algorithm}:{family}:{seq}", "session_id": session_id,
                            "reference_id": reference["reference_id"], "encoder": reference["encoder"],
                            **attribution, "algorithm": algorithm, "operational": algorithm == policy,
                            "category": family, "sequence": seq, "timestamp": frontier, "state": "DRIFT_CONFIRMED",
                            "logical_seconds": row["logical_seconds"], "before_sequence": lead_in,
                            "after_sequence": seq, "evidence": qualifying, "in_band_checks": 0,
                            "severity_effect_floors": severity, "peak_effect_floors": severity,
                            "persistence_checks": max(m["persistence"] for m in qualifying),
                            "impact": current_support,
                        }
                        episodes.append(episode)
                        open_episodes[key] = episode
                    elif episode:
                        affected = {m["signal"] for m in episode["evidence"]}
                        observed_measures = [m for m in measures if m["signal"] in affected]
                        if any(m["direction"] for m in observed_measures):
                            episode["in_band_checks"] = 0
                            episode["peak_effect_floors"] = max(
                                episode["peak_effect_floors"], *(m["effect_in_floors"] for m in observed_measures))
                        elif {m["signal"] for m in observed_measures} == affected:
                            episode["in_band_checks"] += 1
                            if episode["in_band_checks"] >= 3:
                                episode.update(state="RESOLVED", closed_at_sequence=seq, resolution="in_band")
                                open_episodes.pop(key)
                                episode = None
                domain = [name for name, (kind, _) in SIGNALS.items() if kind == family]
                warning = any(channels[algorithm][name].last_alarm is not None and
                              seq - channels[algorithm][name].last_alarm <= 12 for name in domain)
                supported = any(channels[algorithm][name].enabled and len(channels[algorithm][name].recent) >= 4
                                for name in domain)
                if family == "performance":
                    supported = supported and current["images"] >= 12 and min(current["defects"], baseline["defects"]) >= 15
                if seq < WARMUP:
                    state = "WARMING_UP"
                elif family != "visual" and not model_ready:
                    state = "UNAVAILABLE"
                elif episode:
                    state = "DRIFT_CONFIRMED"
                elif warning:
                    state = "WARNING"
                else:
                    state = "STABLE" if supported else "INSUFFICIENT_EVIDENCE"
                states[f"{algorithm}:{family}"] = state
        timeline.append({"sequence": seq, "logical_seconds": row["logical_seconds"], **attribution,
                         "signals": {**values, **observed}, "states": states, "impact": current_support,
                         "evidence": evidence, "operational_ms": row.get("inference_ms"),
                         "visual_diagnostics": row["visual"], "prediction_diagnostics": row["signals"],
                         "released_sources": [source for source, _ in released_now]})
    return {"river_version": river_version, "session_id": session_id, "profile": profile,
            "policy": policy, "reference_id": reference["reference_id"], "processed": len(events),
            "alarms": alarms, "episodes": episodes, "timeline": timeline}


def timestamp(value):
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        from datetime import timezone

        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed

