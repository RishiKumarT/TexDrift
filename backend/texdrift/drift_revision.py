"""Versioned P4 revision using disjoint confirmation blocks."""
from collections import deque

import numpy as np
from river import __version__ as river_version
from river import drift

from .drift_engine import ALGORITHMS, BINS, distance, fit, parameters, timestamp, valid
from .drift_performance import AUDIT_IMAGES, class_totals, performance_block

REVISION = "p4-r2"
MODEL_KEYS = ("model_id", "model_version", "deployment_generation", "imgsz")
SIGNALS = {
    "embedding_distance": ("visual", 8, .02),
    "brightness": ("visual", 8, .06),
    "contrast": ("visual", 8, .05),
    "defect_presence": ("prediction", 8, .20),
    "class_distance": ("prediction", 12, .14),
    "confidence_distance": ("prediction", 12, .14),
}
DISTANCES = {"class_distance", "confidence_distance"}
OPTIONS = {"ADWIN": {"guarded": .02, "responsive": .10},
           "PageHinkley": {"guarded": 2.4, "responsive": 1.2}}
DEFAULT = dict.fromkeys(ALGORITHMS, "guarded")


def make_detector(algorithm, setting, *, increases_only=False):
    option = OPTIONS[algorithm][setting]
    if algorithm == "ADWIN":
        return drift.ADWIN(delta=option, clock=1, min_window_length=3 if increases_only else 5,
                           grace_period=6 if increases_only else 10)
    return drift.PageHinkley(min_instances=5 if increases_only else 12, delta=.005, threshold=option, alpha=.999,
                             mode="up" if increases_only else "both")


def frame_signals(row, centroid):
    return {"embedding_distance": float(np.clip((1 - np.dot(row["embedding"], centroid)) / 2, 0, 1)),
            "brightness": row["visual"].get("brightness"), "contrast": row["visual"].get("contrast"),
            "defect_presence": int(row["signals"]["present"])}


def block_distances(rows, reference):
    scores = [[v for v in row["signals"]["confidence"] if valid(v)] for row in rows]
    counts = np.sum([row["signals"]["class_counts"] for row in rows], axis=0)
    scores_flat = [v for frame in scores for v in frame]
    if len(scores_flat) < 8 or sum(bool(frame) for frame in scores) < 4:
        return dict.fromkeys(DISTANCES)
    return {"class_distance": distance(counts, reference["class_counts"]),
            "confidence_distance": distance(np.histogram(scores_flat, bins=BINS)[0],
                                            reference["confidence_histogram"])}


def fit_revision(record, events):
    ref = fit(record, events)
    rows = [e["observation"] for e in events]
    samples = {key: [] for key in SIGNALS}
    for row in rows:
        for key, value in frame_signals(row, ref["centroid"]).items():
            samples[key].append(value)
    for start in range(0, len(rows) - 11, 12):
        for key, value in block_distances(rows[start:start + 12], ref["prediction"]).items():
            samples[key].append(value)
    released = [e["performance"]["by_class"] for e in events if e["released_at"] and e["performance"]
                and e["performance"].get("by_class")]
    ref["revision"] = REVISION
    ref["class_performance"] = class_totals(released)
    ref["parameters"] = {key: parameters(samples[key], floor) for key, (_, _, floor) in SIGNALS.items()}
    return ref


class EvidenceChannel:
    def __init__(self, algorithm, key, setting, stats):
        self.algorithm, self.key, self.stats = algorithm, key, stats
        self.size = SIGNALS[key][1]
        self.increases_only = key in DISTANCES
        self.enabled = stats["n"] >= (3 if self.increases_only else 12)
        self.detector = make_detector(algorithm, setting, increases_only=self.increases_only)
        self.pending, self.recent = [], deque(maxlen=2)
        self.direction, self.streak, self.block = 0, 0, 0
        self.last_supported = False
        if self.enabled:
            for value in stats["prime"]:
                self.detector.update(value)

    def add(self, value, seq, alarms, attribution):
        if not self.enabled or not valid(value):
            return
        self.detector.update(value)
        if self.detector.drift_detected:
            alarm = {"algorithm": self.algorithm, "signal": self.key, "sequence": seq, "source_sequence": seq,
                     "value": value, **attribution, "first_stage": None, "disposition": "pending"}
            if self.algorithm == "ADWIN":
                alarm.update(width=float(self.detector.width), variance=float(self.detector.variance),
                             mean=float(self.detector.estimation))
            alarms.append(alarm)
            self.pending.append(alarm)

    def check(self, supplied):
        self.block += 1
        minimum = 1 if self.increases_only else 6
        values = [v for v in supplied if valid(v)]
        self.last_supported = self.enabled and len(values) >= minimum
        self.recent.append(self.pending)
        self.pending = []
        effect = sum(values) / len(values) - self.stats["center"] if self.last_supported else None
        floor = self.stats["floor"]
        direction = (1 if effect >= floor else -1 if not self.increases_only and effect <= -floor else 0) if effect is not None else 0
        self.streak = self.streak + 1 if direction and direction == self.direction else int(bool(direction))
        self.direction = direction
        active = [a for bucket in self.recent for a in bucket if a["disposition"] != "confirmed"]
        reason = ("support" if not self.last_supported else "effect_floor" if not direction else
                  "persistence" if self.streak < 2 else "alarm_required" if not active else "eligible")
        for alarm in active:
            if alarm["first_stage"] is None:
                alarm["first_stage"] = reason
            alarm["disposition"] = reason
        return {"signal": self.key, "block": self.block, "support": len(values), "stage": reason,
                "reference_mean": self.stats["center"], "recent_mean": sum(values) / len(values) if values else None,
                "reference_p10_p90": self.stats.get("p10_p90"),
                "recent_p10_p90": np.quantile(values, [.1, .9]).tolist() if values else None,
                "effect": effect, "effect_in_floors": abs(effect) / floor if effect is not None else None,
                "floor": floor, "direction": direction, "persistence": self.streak,
                "alarm_sequence": active[-1]["sequence"] if active else None}, active if reason == "eligible" else []


def analyze_revision(events, reference, *, session_id, settings, policy):
    if set(settings) != set(ALGORITHMS) or any(v not in OPTIONS[a] for a, v in settings.items()) or (policy is not None and policy not in ALGORITHMS):
        raise ValueError("Unknown revised detector settings")

    def new_channel(algorithm, key):
        return EvidenceChannel(algorithm, key, settings[algorithm], reference["parameters"][key])

    channels = {a: {k: new_channel(a, k) for k in SIGNALS} for a in ALGORITHMS}
    alarms, episodes, timeline, open_episodes = [], [], [], {}
    blocks = {key: [] for key in SIGNALS if key not in DISTANCES}
    prediction_block, audit = [], []
    latest_audit = performance_block([], reference["class_performance"])
    prior_model, next_label, adverse, favourable = None, 0, 0, 0
    for seq, event in enumerate(events, 1):
        row = event["observation"]
        if seq != event["sequence"] or row["encoder"] != reference["encoder"]:
            raise ValueError("Monitoring requires contiguous observations from the frozen encoder")
        model = {key: row[key] for key in MODEL_KEYS}
        compatible = all(reference["prediction"][k] == v for k, v in model.items())
        if model != prior_model:
            if prior_model is not None:
                for key in list(open_episodes):
                    if key[1] != "visual":
                        open_episodes.pop(key).update(state="RESOLVED", closed_at_sequence=seq,
                                                       resolution="deployment_changed")
                for algorithm in ALGORITHMS:
                    for key, (family, _, _) in SIGNALS.items():
                        if family == "prediction":
                            channels[algorithm][key] = new_channel(algorithm, key)
            prior_model = model
            blocks["defect_presence"].clear()
            prediction_block.clear()
            audit.clear()
            adverse = favourable = 0
            latest_audit = performance_block([], reference["class_performance"])
        frontier = event["processed_at"]
        values = frame_signals(row, reference["centroid"])
        blocks_due, releases = {}, []
        for key, val in values.items():
            if key == "defect_presence" and not compatible:
                continue
            block = blocks[key]
            block.append(val)
            if len(block) == SIGNALS[key][1]:
                blocks_due[key] = list(block)
                block.clear()
        if compatible:
            prediction_block.append(row)
            if len(prediction_block) == 12:
                for key, val in block_distances(prediction_block, reference["prediction"]).items():
                    values[key], blocks_due[key] = val, [val]
                prediction_block.clear()
        else:
            values["defect_presence"] = None

        def episode_for(algorithm, category, evidence, severity, persistence):
            return {"id": f"{session_id}:{algorithm}:{category}:{seq}", "session_id": session_id,
                    "reference_id": reference["reference_id"], "encoder": reference["encoder"], **model,
                    "algorithm": algorithm, "operational": algorithm in (policy, "LabelAudit"),
                    "category": category, "sequence": seq, "timestamp": frontier,
                    "state": "DRIFT_CONFIRMED", "logical_seconds": row["logical_seconds"],
                    "before_sequence": max(1, seq - (24 if category != "visual" else 16)), "after_sequence": seq,
                    "evidence": evidence, "persistence_checks": persistence, "severity_effect_floors": severity,
                    "impact": latest_audit, "in_band_checks": 0, "in_band_by_signal": {m["signal"]: 0 for m in evidence}}

        completed_audits = []
        while next_label < seq:
            item = events[next_label]
            if (item["label_release_sequence"] > seq or not item["released_at"]
                    or timestamp(item["released_at"]) > timestamp(frontier)):
                break
            next_label += 1
            if not (item["performance"] and compatible and all(item["observation"][k] == v for k, v in model.items())):
                continue
            releases.append(item["sequence"])
            audit.append(item["performance"])
            if len(audit) < AUDIT_IMAGES:
                continue
            latest_audit = performance_block(audit, reference["class_performance"])
            completed_audits.append(latest_audit)
            audit.clear()
            adverse = adverse + 1 if latest_audit["supported_loss"] else 0
            favourable = favourable + 1 if latest_audit["status"] == "NO_DETERIORATION_DETECTED" else 0
            key = ("LabelAudit", "performance")
            if adverse >= 2 and key not in open_episodes:
                evidence = {"signal": "class_adjusted_recall", "direction": -1,
                            "reference_mean": latest_audit["reference_expected_recall"],
                            "recent_mean": latest_audit["comparable_recall"],
                            "effect": -latest_audit["recall_loss"], "alarm_sequence": None}
                episode = episode_for(*key, [evidence], latest_audit["recall_loss"] / latest_audit["minimum_drop"], adverse)
                episodes.append(episode)
                open_episodes[key] = episode
            elif favourable >= 2 and key in open_episodes:
                open_episodes.pop(key).update(state="RESOLVED", closed_at_sequence=seq, resolution="in_band")

        values = {key: values.get(key) for key in SIGNALS}
        checked, states = {}, {}
        for algorithm in ALGORITHMS:
            for key, value in values.items():
                channels[algorithm][key].add(value, seq, alarms, model)
            for family in ("visual", "prediction"):
                key = (algorithm, family)
                domain = [k for k, (group, _, _) in SIGNALS.items() if group == family]
                checks = [(channels[algorithm][k].check(blocks_due[k])) for k in domain if k in blocks_due]
                measures = [m for m, _ in checks]
                qualified = [m for m in measures if m["stage"] == "eligible"]
                if measures:
                    checked[f"{algorithm}:{family}"] = measures
                current = open_episodes.get(key)
                if qualified:
                    for _, accepted in checks:
                        for alarm in accepted:
                            alarm["disposition"] = "confirmed"
                    if not current:
                        current = episode_for(*key, qualified, max(m["effect_in_floors"] for m in qualified),
                                              max(m["persistence"] for m in qualified))
                        episodes.append(current)
                        open_episodes[key] = current
                if current:
                    recovery = current["in_band_by_signal"]
                    for measure in measures:
                        signal = measure["signal"]
                        if signal in recovery and measure["effect"] is not None:
                            recovery[signal] = 0 if measure["direction"] else recovery[signal] + 1
                    current["in_band_checks"] = min(recovery.values())
                    if current["in_band_checks"] >= 2:
                        open_episodes.pop(key).update(state="RESOLVED", closed_at_sequence=seq, resolution="in_band")
                        current = None
                supported = any(channels[algorithm][k].last_supported for k in domain)
                states[f"{algorithm}:{family}"] = ("UNAVAILABLE" if family == "prediction" and not compatible else
                                                   "DRIFT_CONFIRMED" if current else
                                                   "WARNING" if any(m["alarm_sequence"] for m in measures) else
                                                   "STABLE" if supported else "INSUFFICIENT_EVIDENCE")
        states["LabelAudit:performance"] = ("UNAVAILABLE" if not compatible else "DRIFT_CONFIRMED"
                                             if ("LabelAudit", "performance") in open_episodes else latest_audit["status"])
        timeline.append({"sequence": seq, "logical_seconds": row["logical_seconds"], **model, "signals": values,
                         "states": states, "impact": latest_audit, "evidence": checked, "released_sources": releases,
                         "audit_pending_images": len(audit), "completed_audits": completed_audits,
                         "operational_ms": row.get("inference_ms"), "visual_diagnostics": row["visual"],
                         "prediction_diagnostics": row["signals"]})
    for alarm in alarms:
        if alarm["first_stage"] is None:
            alarm.update(first_stage="awaiting_block", disposition="awaiting_block")
    return {"river_version": river_version, "revision": REVISION, "session_id": session_id,
            "profile": REVISION, "settings": settings, "policy": policy, "reference_id": reference["reference_id"],
            "processed": len(events), "alarms": alarms, "episodes": episodes, "timeline": timeline}

