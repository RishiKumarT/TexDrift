"""Deterministic recommendation-only adaptation rules."""
from math import ceil, isfinite

from pydantic import BaseModel, Field

POLICY_ID = "p5-conservative"
POLICY_VERSION = "1.0"
MONITOR_POLICY = "p4-operational-v1"
RESOURCES = ("gpu_minutes", "cpu_minutes", "labels")
MODEL_ACTIONS = {"RECALIBRATE_CONFIDENCE", "FINE_TUNE", "FULL_RETRAIN"}
ACTIONS = ("RETAIN_MODEL", "COLLECT_LABELS", "RECALIBRATE_CONFIDENCE", "FINE_TUNE", "FULL_RETRAIN")


class PolicyConfig(BaseModel):
    gpu_minutes: float = Field(0, ge=0, allow_inf_nan=False)
    cpu_minutes: float = Field(30, ge=0, allow_inf_nan=False)
    labels: int = Field(100, ge=0)
    venue: str = Field("tesla_t4", pattern="^(tesla_t4|local_cpu)$")
    cooldown_frames: int = Field(24, ge=1)
    audit_images: int = Field(50, ge=12)
    audit_groups: int = Field(10, ge=2)
    fine_images: int = Field(100, ge=1)
    full_images: int = Field(200, ge=1)
    collect_batch: int = Field(20, ge=1)
    calibration_images: int = Field(100, ge=1)
    fine_epochs: int = Field(20, ge=1)
    full_epochs: int = Field(30, ge=1)

    def caps(self):
        return {key: getattr(self, key) for key in RESOURCES}


def spend(**values):
    return {key: values.get(key, 0) for key in RESOURCES}


def capacity(config, used=None, reserved=None):
    used = used or spend()
    reserved = reserved or spend()
    return {"caps": config.caps(), "used": used, "reserved": reserved,
            "remaining": {k: max(0, round(config.caps()[k] - used[k] - reserved[k], 4)) for k in RESOURCES}}


def estimate(action, config, eligible_images, anchors, *, label_request=0, calibration_cpu_minutes=None):
    if action == "RETAIN_MODEL":
        return {"resources": spend(), "workload": {}, "anchor": None}
    if action == "COLLECT_LABELS":
        return {"resources": spend(labels=label_request), "workload": {"labelled_images": label_request},
                "anchor": None}
    if action == "RECALIBRATE_CONFIDENCE":
        if (isinstance(calibration_cpu_minutes, (int, float)) and isfinite(calibration_cpu_minutes)
                and calibration_cpu_minutes > 0):
            return {"resources": spend(cpu_minutes=calibration_cpu_minutes),
                    "workload": {"images": eligible_images}, "anchor": "measured_calibration_fit"}
        return {"resources": None, "workload": {"images": eligible_images},
                "anchor": None, "unknown": "Recalibration fit time has not been benchmarked."}
    fine = action == "FINE_TUNE"
    images = min(1373, eligible_images) + eligible_images if fine else 1373 + eligible_images
    epochs = config.fine_epochs if fine else config.full_epochs
    anchor = anchors["refinement" if fine else "baseline"] if config.venue == "tesla_t4" else anchors["cpu_smoke"]
    workload = {"images": images, "epochs": epochs, "imgsz": 640, "venue": config.venue,
                "validation_images_proxy": 374, "batch": 8 if config.venue == "tesla_t4" else 4,
                "seed": 42, "historical_train_images": images - eligible_images}
    if anchor["imgsz"] != workload["imgsz"] or (config.venue == "local_cpu" and images > anchor["images"]):
        return {"resources": None, "workload": workload, "anchor": anchor["id"],
                "unknown": "The 320px CPU smoke run does not support a 640px training estimate."}
    gpu = anchor["duration_s"] * images * epochs / (anchor["images"] * anchor["epochs"]) / 60
    benchmark = anchors["cpu_inference"]
    validation = (benchmark["load_s"] + 374 * benchmark["p95_ms"] / 1000) / 60
    return {"resources": spend(gpu_minutes=ceil(gpu * 100) / 100,
                               cpu_minutes=ceil(validation * 100) / 100),
            "workload": workload, "anchor": anchor["id"], "validation_anchor": benchmark["id"],
            "validation_note": "CPU inference-only proxy. Aggregate validation and external wait are unmeasured."}


def decide(evidence, config, budget, anchors):
    """Policy consumes projected as-of observations and emits a deterministic materialized decision."""
    performance = evidence.get("performance")
    novelty = evidence.get("drift", [])
    support = evidence["audit"]
    available = evidence["adaptation"]
    classes = support["affected"]
    confirmed = bool(performance and performance["supported_loss"] and performance["loss_lower_bound"] > 0
                     and performance["recall_loss"] >= .05)
    representative = (confirmed and support["images"] >= config.audit_images and support["groups"] >= config.audit_groups
                      and support["blocks"] >= 2 and support["affected_opportunities"] >= 30 and bool(classes))
    diagnostic = evidence.get("reliability") or {}
    # A threshold sweep on held-out data must demonstrate a separate operating-point issue.
    threshold_evidence = (diagnostic.get("disjoint") is True and diagnostic.get("ranking_localization_ok") is True
                          and diagnostic.get("threshold_tradeoff_supported") is True
                          and diagnostic.get("images", 0) >= config.calibration_images
                          and min(diagnostic.get("matched", 0), diagnostic.get("unmatched", 0)) >= 30)
    previous = evidence["history"]
    reasons = {action: [] for action in ACTIONS}
    if not (novelty or performance or threshold_evidence):
        reasons["COLLECT_LABELS"].append("No confirmed operational drift or performance concern.")
    training_data_ready = (available["images"] >= config.fine_images and available["groups"] >= 10
                           and classes and all(available["class_boxes"][i] >= 20 for i in classes))
    if representative and training_data_ready:
        reasons["COLLECT_LABELS"].append("Released data already supports investigation. Extra labels do not resolve a compute or lifecycle blocker.")
    if not available["unreleased"]:
        reasons["COLLECT_LABELS"].append("No unreleased adaptation samples are available for investigation.")
    if not threshold_evidence:
        reasons["RECALIBRATE_CONFIDENCE"].append("No independent threshold trade-off with adequate matched and unmatched detections.")
    for action, images, groups, boxes in (("FINE_TUNE", config.fine_images, 10, 20),
                                           ("FULL_RETRAIN", config.full_images, 20, 30)):
        if not representative:
            reasons[action].append("Insufficient representative, released class-adjusted recall evidence.")
        if (available["images"] < images or available["groups"] < groups
                or not classes or any(available["class_boxes"][i] < boxes for i in classes)):
            reasons[action].append(f"Requires {images} released adaptation images, {groups} groups and {boxes} boxes per affected class.")
        if not available["historical_ready"]:
            reasons[action].append("Verified historical training and train-validation manifests are required.")
    if not (previous["failed_fine_tune"] and len(classes) >= 2 and performance and performance["recall_loss"] >= .10):
        reasons["FULL_RETRAIN"].append("Requires failed comparable fine-tuning and a broad multi-class recall loss.")
    else:
        reasons["FINE_TUNE"].append("Independent validation rejected the comparable fine-tuning attempt.")
    if previous["cooldown"] or previous["duplicate"] or previous["pending"]:
        for action in MODEL_ACTIONS:
            if previous["cooldown"]:
                reasons[action].append("An earlier intervention is inside the configured cooldown.")
            if previous["duplicate"]:
                reasons[action].append("An intervention already covers this episode and released sample set.")
            if previous["pending"]:
                reasons[action].append("An earlier approved intervention still holds a resource reservation.")

    options = {}
    label_request = min(config.collect_batch, available["unreleased"], int(budget["remaining"]["labels"]))
    for action in ACTIONS:
        sample_count = diagnostic.get("images", 0) if action == "RECALIBRATE_CONFIDENCE" else available["images"]
        cost = estimate(action, config, sample_count, anchors, label_request=label_request,
                        calibration_cpu_minutes=diagnostic.get("fit_cpu_minutes"))
        resource = cost["resources"]
        if action == "COLLECT_LABELS" and not label_request:
            reasons[action].append("No label capacity remains for a request.")
        if resource is None:
            reasons[action].append(cost["unknown"])
        elif any(resource[k] > budget["remaining"][k] for k in RESOURCES):
            reasons[action].append("Estimated workload exceeds at least one remaining resource cap.")
        options[action] = {"eligible": not reasons[action], "reasons": reasons[action], "estimate": cost}

    selected = next(action for action in ("RECALIBRATE_CONFIDENCE", "FINE_TUNE", "FULL_RETRAIN",
                                           "COLLECT_LABELS", "RETAIN_MODEL") if options[action]["eligible"])
    if selected in MODEL_ACTIONS:
        state, explanation = "recommended", "Supported intervention fits the recorded evidence and resource gates."
    elif selected == "COLLECT_LABELS":
        state, explanation = "recommended", "Collect representative labels and continue inspecting with the incumbent."
    elif performance or threshold_evidence:
        state, explanation = "blocked", "Measured concern remains. Intervention prerequisites or resources are unavailable."
    else:
        state, explanation = "retained", "Continue inspecting with the incumbent. No eligible intervention is justified."
    return {"selected_action": selected, "state": state, "options": options, "explanation": explanation,
            "representative_performance": representative, "causation": "not_established"}

