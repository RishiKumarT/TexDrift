# Initial P4 drift monitoring and verification

The owner verified the initial Docker builds, migration, dependencies, Ruff, frontend build and all 22 tests. Initial ADWIN matched 0/10 introduced shifts. Page-Hinkley matched 4/10 and produced one false confirmation. The owner held approval and authorized a focused refinement. The historical protocol follows. See the [refinement verification record](P4_REFINEMENT_VERIFICATION.md) for revised evidence. The owner subsequently verified 27 tests, dependency and Ruff checks, healthy services and the production build, and approved guarded Page-Hinkley with ADWIN retained for comparison. The owner officially approved P4 after the final runtime passed all 29 automated tests, dependency checks, Ruff and the frontend production build. All five manual dashboard checks passed. [Frozen policy and final verification](P4_POLICY_VERIFICATION.md).

## Reproducible reference and signals

The fitted P3 reference is `2b0d2f14-fc48-48ae-aa01-088dd7f310cc`, with 117 development frames in seven capture-proxy groups. P4 rebuilds its statistics from those persisted stable observations and checks the sample count, normalized centroid, encoder identity, deployment identity, class totals and confidence histogram. The visual reference uses MobileNetV3-Small's unit-normalized 576-dimensional embeddings and RGB input features. Prediction reference attribution includes model ID/version, deployment generation and input resolution. Audit reference totals include only released labels for that same model. Incoming replay observations never refit the reference.

| Channel | Definition and scale | Direction and eligibility | Initial raw floor |
|---|---|---|---:|
| Embedding distance | (1 − cosine to reference centroid) / 2, clipped to [0,1] | Increase. Encoder identity must match. | 0.012 |
| Brightness | P3 normalized mean luminance, [0,1] | Increase or decrease. | 0.06 |
| Predicted-positive frequency | Bernoulli per frame. One means at least one retained prediction. Mean is the fraction of predicted-positive frames. | Increase or decrease. Match the prediction reference deployment. | 0.20 |
| Class mix | Base-2 Jensen–Shannon distance from reference class proportions, computed over the last 16 frames with 0.5 pseudocount per class, [0,1] | Increase. At least eight retained boxes across a full window. | 0.16 |
| Confidence mix | Same distance using ten equal confidence bins from 0 to 1, [0,1] | Increase. Same support requirement. A frame without boxes supplies no confidence score. | 0.14 |
| Missed-box fraction | FN/(TP+FN) for each released defect-positive frame, [0,1] | Increase. Unavailable for defect-free or unreleased frames. | 0.15 |

Contrast, RGB means, detection counts, per-class counts, confidence statistics and latency remain diagnostic. The two visual channels avoid monitoring correlated embedding components and separate overall appearance from a directional lighting signal. Contrast and colour shifts may change the embedding distance. The input representation cannot reliably identify the physical cause. Class/confidence channels share observations and any interpretation of their apparent agreement must account for that dependence.

The detector transformation is `clip(0.5 + (x − median)/(8s), 0, 1)` where `s = max(1.4826 × MAD, initial floor / 2)`. Median, MAD, last 32 valid priming observations and reference mean are fixed by the baseline. At least 12 eligible reference values are required for a channel. The scale floor keeps constants usable and clipping bounds the influence of an outlier on River. Confirmation compares the mean of up to eight recent eligible values against the original reference mean on the untransformed scale. At least four recent values are needed. P10/P90 ranges and sample support contextualize those means. Missing and nonfinite scalar values are omitted.

## Detectors and episodes

| Setting | Sensitive | Conservative |
|---|---:|---:|
| ADWIN delta | 0.02 | 0.002 |
| Page-Hinkley threshold | 2 | 4 |

Both use pinned River 0.22.0. ADWIN checks every valid update, with a minimum subwindow of five and a grace period of ten. Capture width, variance and mean immediately when River raises a flag. Page-Hinkley uses a minimum of 12 observations, delta 0.005 and alpha 0.999. It runs in both directions for brightness and presence, and in increase mode for distances and miss fraction. Both detectors receive the same bounded observations, primed from the same reference. River handles reset after each raw flag. Reconstructing a session initializes and replays the same input order.

An episode starts at a four-frame check after warm-up when the same channel crosses its raw effect floor in the same direction in at least two of the last three checks, with an algorithm alarm no older than 12 frames. Checks begin at frame 12. A family aggregates its eligible channels into one episode per algorithm. The operational contract uses the algorithm selected during calibration and preserves the other for comparison. The gates reduce correlated repeat alerts. They provide no formal family-wise error guarantee. An out-of-band measure on an affected channel keeps an open episode active. Three supported in-band checks resolve it. After resolution, fresh persistent evidence and a recent alarm can open a new episode. A deployment change closes model-dependent episodes and disables those channels until a compatible reference is available. The visual channels continue on the original encoder reference.

The dashboard distinguishes warming up, stable, warning, confirmed, insufficient-evidence and unavailable family states. Resolved episodes remain in history. Severity is the largest qualifying raw departure at confirmation divided by its floor. The event separately records its peak through follow-up. Persistence counts same-direction qualifying checks. Neither is a probability. Events record contemporaneous labelled support separately from visual and prediction evidence.

## Delayed labels and performance

P3 performs class-aware, confidence-ordered one-to-one matching at IoU 0.50 using retained YOLO predictions at confidence 0.25. P4 consumes matched TP, FP and FN in source order after the scheduled release sequence **and** recorded release time are observable. The worker commits labels after writing the current frame timestamp, so the next frame normally exposes the release to P4. The final frame has no subsequent checkpoint, and labels released after its timestamp are therefore absent from detector evidence. Earlier snapshots remain reproducible. The last 16 audited frames form the displayed totals. Precision is TP/(TP+FP) and recall TP/(TP+FN). Undefined ratios stay null. Negative frames still inform precision through their false positives. Performance confirmation also requires at least 12 audited frames, at least 15 defects in the current audit and in the reference, and a recall drop of at least 0.15. A check needs a newly released defect-positive frame within its four-frame interval. Rare positive observations can leave performance unsupported. No AP is derived from individual frames.

## Development experiment and scoring

Calibration and assessment use only the 100-frame P3 development replay cohort. Alternate sorted capture-proxy groups yield five groups with 28 images for calibration and five with 72 images for assessment. The 117 reference images are group-disjoint from both. The actual frozen manifest successfully produced all 14 ordered plans. The two calibration traces contain 24 stable and 24 abrupt-brightness frames at seed 42. For each channel, the 90th percentile absolute stable departure supplies the floor bounded between its initial floor and twice that value. Magnitude is estimated before the algorithm sweep. Selection minimizes confirmed episodes in stable/pre-onset windows, then prioritizes matching the abrupt brightness event, fewer frames of delay, the conservative profile and Page-Hinkley. This is a small operating-point comparison and estimates no general error rate.

The assessment uses 36 frames at each of seeds 17 and 29 for stable conditions, abrupt brightness, gradual brightness, contrast, class-mix enrichment and capture-proxy appearance shifts. Shifts start at frame 13. Brightness and contrast use factor 0.55. The gradual ramp lasts eight frames. Class mix targets 50% class-0-positive images after onset with a class-0-free prefix. Capture-proxy groups before and after onset are disjoint within that trace. Each algorithm receives the exact same ordered observations. A repeated image and transformation may reuse measured model/encoder output in this offline experiment through an explicit cache. Live replay executes inference normally. Different seeds and transformations can share underlying images and groups. The report treats runs as repeated conditions and draws no independent-sample inference from them.

The first new episode in the expected family from frame 13 through 36 counts as a match, with delay measured from frame 13 at 1.5 logical FPS. Episode starts before onset and episodes in wholly stable controls count as false confirmations. Later matches are repeats, other families are reported separately, and no match is a miss. Raw flags have separate counts. A scheduled class enrichment need not shift the deployed detector's predictions enough to be observable. Synthetic input changes alone establish neither actual concept drift nor detection degradation. Final replay and final scoring data remain reserved for P8.

## Persistence and P5 input

`POST /api/v1/drift/sessions/{id}/refresh` rebuilds and stores the report when the committed replay frontier advances. Each session locks its replay row, binds a reference and configuration on first refresh and traverses unique contiguous frames. Polling an unchanged frontier returns the existing report. `GET /api/v1/drift/sessions/{id}` reads the persisted snapshot. The application has no background detector loop. A client or driver needs to request refreshes, and experiments have a dedicated runner. Rebuilding is linear in observations per refresh and bounded by development replay length. Detector state stays session-specific without serializing River's native internals.

P5 can consume entries in `episodes` with `operational=true` and `state=DRIFT_CONFIRMED`. Use `id` for idempotency and `session_id`, `model_id`, `model_version`, `deployment_generation`, `encoder` and `reference_id` for attribution. `category`, `sequence`, `timestamp`, `logical_seconds`, `algorithm`, `evidence`, `persistence_checks`, `severity_effect_floors` and `impact` describe the observed event. `impact` includes the available rolling labelled count, TP/FP/FN, defect count, precision, recall, recall loss and support decision at confirmation. The parent snapshot carries the calibration ID and source-reference digest. Event IDs persist through resolution. Scenario truth, unreleased labels and future audit values are excluded from the contract.

## Verification status

- Static protocol dry-run on the actual development manifest produced 117 reference, 28 calibration and 72 assessment images and successfully planned all cases.
- Independent live P3 API verification reproduced the 117 × 576 embedding centroid with zero maximum absolute difference and matched class count totals [95, 9, 8, 10] and the confidence histogram. Version 1, generation 1 reference labels yielded 54 TP, 68 FP, 202 FN, 0.443 precision and 0.211 recall under the P3 audit rule. These are development reference counts, separate from P2 validation.
- The previously completed stable and abrupt P3 sessions each exposed 24 contiguous genuine frames. At the closing frame timestamp each had 20 eligible labels and four pending or later releases. This checks the P3 data available to P4. Drift decisions for those sessions are pending deployment.
- All 32 backend Python sources compiled. Both modified JSX modules passed parsing with a local esbuild binary. Compose configuration parsing and Git whitespace checks passed.
- The initial owner-side run completed calibration, controlled assessment and migrations. The initial results are preserved. The revised run has its own verification record and approval gate.
- The two artifact files are immutable. Successful development execution writes `data/p2/drift-calibration.json` and `data/p2/drift-experiment.json`. The latter records exact sample order, case results, logical delays, raw flags, episode matching, individual analysis times and algorithm agreement. Git ignores these generated artifacts.
- Readiness requires the recorded live experiment, endpoint checks, automated tests and the operator dashboard check.

## Owner verification

Run from the repository root in regular PowerShell with Docker Desktop running.

```powershell
docker compose build migrate api worker frontend
docker compose run --rm --no-deps migrate
docker compose up -d --no-deps --wait --wait-timeout 120 api worker frontend
docker compose exec -T api python -m pip check
docker compose exec -T api ruff check .
docker compose exec -T api python -m pytest -q
docker compose exec -T frontend npm run build
docker compose run --rm --no-deps worker python -m texdrift.drift_experiment
$api = 'http://localhost:8000/api/v1'
Invoke-RestMethod "$api/drift/comparison" | Select-Object -ExpandProperty summary | ConvertTo-Json -Depth 10
foreach ($id in @('f5386d22-91d8-4b9c-818e-a3631b223303','d168a7ab-00d8-4581-b29e-d80f26d87b34')) {
    $report = Invoke-RestMethod -Method Post "$api/drift/sessions/$id/refresh"
    $report | Select-Object session_id, processed, profile, policy, calibration_id, analysis_ms
    $report.episodes | Select-Object id, category, algorithm, sequence, state
    Invoke-RestMethod "$api/drift/sessions/$id" | Select-Object processed, calibration_id
}
```

Run calibration before first refreshing the verification sessions so their configuration is frozen with the calibration ID. If a session is already pinned to provisional settings, create a fresh development replay with the existing reference. If the experiment directory already contains both generated JSON files, reuse its recorded results. A fresh isolated run accepts `--output /models/<new-folder>`.

Open `http://localhost:5174`, select **Monitoring**, then choose a completed development replay with the fitted reference. Check the reference ID, algorithm status and selected operating settings. Confirm raw River flags are distinguished from confirmed episodes, inspect signal ranges and recent inputs, and open any episode to review its earlier and confirmation frames, effect, persistence and audit support. Select a running replay to verify increasing frame and release counts, then pause and confirm that repeated refreshes preserve the same report. Review the development experiment table for both algorithms and its scenario scoring.

