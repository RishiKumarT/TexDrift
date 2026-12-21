# Experimental evaluation

## Freeze before final replay

Version dataset/split manifests, all scenario transformations, chronological order, seeds, label release schedule, evaluation model/config, detector thresholds, periodic schedule, policy and promotion gates. The evaluator alone accesses scoring-only labels. Prefer distinct source groups within a stream. Reuse the exact stream across arms. Three seeded replications per essential scenario are a target; report reused groups and avoid treating reorders as independent datasets. Use group/block bootstrap for paired differences where sample support permits.

| Scenario | Reproducible intervention | Interpretation |
|---|---|---|
| Stable control | Fixed operating mix and acquisition distribution over the full stream | Baseline for false alarms and unnecessary training |
| Abrupt lighting | At a declared frame apply a fixed brightness/contrast recipe, e.g. clipped 0.70× RGB plus a fixed offset of zero | Synthetic input shift with unchanged annotations |
| Gradual appearance | Ramp contrast from 1 to 0.65 around midpoint intensity and separately trial bounded hue rotation or brightness over a declared transition | Synthetic input shift. Verify visible labels remain valid. |
| Texture or fabric color | Switch or ramp sampling towards distinct fabric groups matched on defect strata where possible | Natural group shift within the archive; report confounding |
| Defect proportion | Change seeded group-stratified sample weights for one or more classes and/or negatives, preserving annotations and avoiding bleed across splits | Realized label-prior shift; input composition can also change |

Exact shift magnitudes, phase lengths and affected class are frozen using development-only streams. For proportion changes, publish achieved multi-label class/negative counts. At least stable, abrupt and gradual conditions are required. Add texture and prior shifts when feasible. A measurable loss is an evaluation outcome independent of scenario type. Input transformations alone do not establish a changed conditional labelling process.

## Strategy protocol

Start all arms with the identical locally validated checkpoint, threshold and time line. Use the same label release schedule, journal of available data, budgets, training presets, validation gates, compute device class and deployment delays. Release audit labels with fixed group sampling and latency. Provide the same training-label opportunity pool to periodic and adaptive arms at the same positions, with equal per-run label budgets. Count labels requested and consumed by each policy. Equivalent compute-budget ceilings apply across arms. Actual resource consumption can differ and is an outcome. Keep scoring-only labels sealed. A scheduled request may use only already eligible labels. Freeze periodic full retrain cadence on development and skip a planned attempt when support or budget is insufficient. Static retains the baseline. Adaptive follows the documented heuristic. Both training arms pay for failed attempts and validate before activation.

For accelerated replay, measure actual training/validation and external waiting and apply a preregistered conversion from elapsed time to the shared replay clock. Activate only at or after eligible completion. If replay ends before the candidate can deploy, report no within-horizon recovery. Do not pause one arm at a convenient point. A separately reported fixed-delay sensitivity replay may isolate policy effects from provider queues. Observe outcomes per frame with the deployed model at that position. Compute AP per sufficiently supported stage/version as primary and label pooled multi-version AP as descriptive.

Compare River detectors in a separate fixed-model replay, with identical scalars, warm-up, episode matching and false alarm accounting. A first matching episode within a predeclared horizon counts as detection. Measure delay from abrupt onset or from gradual onset, also showing delay from ramp completion. Count pre-onset, stable and unmatched alarms separately. Report misses and censored delays.

## Metrics and evidence

- Compute precision and recall using class-aware one-to-one matching at IoU .50 at a frozen operating point, and mAP@50 and mAP@50:95 via the same evaluation version and class support rules. Provide macro/per-class support and rates on negatives.
- Report event detection rate, delay in monitored frames and replay minutes, false episodes per 1,000 stable frames and stable-run false alarm incidence, stratified by signal.
- Report p50/p95 inference latency, monitoring cost, adaptation attempts/promotions, time to candidate/deployment, labelled samples spent, training elapsed time, CPU core-hours, GPU device-hours, peak RAM/VRAM where observable, and external waiting separately. Use the same measured device class and ledger across paired comparisons, otherwise disclose confounding and stratify.
- Report paired post-drift mAP and recall differences over the same scoring frames, recovery relative to pre-shift levels and matched static comparisons, time to reach a preregistered recovery target and clean regression. Use stage windows when AP support is adequate and declare missing metrics.
- Save manifests/configs, decision and label clocks, software/hardware IDs, raw predictions or reproducible artifact references, detector traces, logs and uncertainty. Publish small-sample, null and negative outcomes. If final evidence reveals a design issue, disclose it and reserve fresh evaluation data before retuning.

## Executable final protocol

The bounded capstone protocol, exact manifests and preregistered non-execution criteria are in [P8 verification](P8_VERIFICATION.md). It reports a periodic fine-tuning comparator because the measured full-training anchor exceeds the common cap. Checkpoint v3 supplies only workload timing evidence. Protected final scoring starts after the chronological strategy decisions are written.

### Final protected assessment

All three strategies retained v1. Six scheduled periodic attempts were blocked by the common replay horizon and 14 cost-aware collection recommendations produced zero new grants. No strategy executed an intervention. On the clean final-scoring slice, precision was 0.3350, recall 0.0868, mAP@50 0.1839 and mAP@50:95 0.0830. The paired brightness slice yielded 0.3641, 0.0987, 0.1901 and 0.0829 respectively. Both detectors matched both simulated shifts. Page-Hinkley was faster and had one stable false confirmation. ADWIN had zero across 324 stable frame entries. [Full protected results and artifact digests](P8_VERIFICATION.md) distinguish measured costs from feasibility estimates and the separate rejected research experiment.
