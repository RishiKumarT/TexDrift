# P3 inspection replay and monitoring

P3 replays an explicit ordered plan from the verified FabriD development manifest. The worker uses the existing active-checkpoint inference service for every frame, with model version, PostgreSQL deployment generation, decoded dimensions, boxes and confidence recorded in the observation. The UI labels the source as simulated.

## Cohorts and scenarios

Seed 42 deterministically allocates entire development capture-proxy groups into disjoint cohorts. The verified live manifest yields 117 reference images in seven groups and 100 replay images in ten groups. Reference fits use every reference image with stable input. Evaluation replays use the holdout cohort. Training, adaptation, promotion, final replay and final scoring partitions are excluded from P3 replay paths. The reference and replay cohort choice does not change the approved manifest.

Each session persists its source IDs, source image hashes, one-based sequence, logical seconds since replay origin and transform recipe. Runtime timestamps are recorded independently. Seeded sampling uses unique images. The class-mix scenario uses a prefix without the chosen class and a subsequent target-positive image quota. This is a controlled change in label composition and may change input composition as well. The fabric appearance scenario schedules disjoint capture-proxy groups across the boundary. The stable scenario and photometric scenarios use identical plans for matched comparisons. Brightness and contrast preserve box geometry. Gradual brightness advances to its factor over the configured ramp and stays at that factor until the replay ends. The plan endpoint is simulation metadata. The event endpoint exposes measured observations independently.

## Encoder, signals and reference

The provisional encoder is Torchvision MobileNetV3-Small, ImageNet-1K V1. The feature stack and global average pool produce 576 L2-normalized values. Preprocessing uses RGB, bilinear aspect-preserving 224px letterbox, fill value 114 and ImageNet channel normalization. The checkpoint is verified against Torchvision's filename hash prefix and identified by its complete SHA-256 in every embedding and reference. The encoder is in evaluation mode with gradients disabled and does not depend on the YOLO deployment. [Torchvision weight and model documentation](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_small.html)

Each event carries luminance mean and standard deviation, mean RGB, optional mapped cosine distance to a matching reference centroid, raw normalized embedding, timing, retained-box count, any-box indicator, four class counts and retained-box confidences. Mean and maximum confidence are null for empty predictions. Cosine distance is `(1 - cosine_similarity) / 2`. The reference stores mean, standard deviation and normalized centroid of embeddings, visual summary distributions and separate model-versioned prediction statistics. In-sample reference distances are descriptive. They are not calibrated thresholds. PCA, drift decisions and adaptation are deferred. A reference never updates automatically during replay.

A session runs as one Celery job per start or resume. A claimed token plus transactional sequence and status checks prevent stale workers committing across a pause, resume or stop. In case of a hard worker loss, the operator can pause then resume the interrupted session to issue a new token and continue from the committed position. One worker slot means a long replay can defer other jobs. The replay is paced at a default target of 1.5 FPS and does not drop images when slower. The performance endpoint reports observed FPS and p50/p95 of load/transform, detector wall time, encoder, scalar calculation, persistence flush and processing through the final flush. Observed FPS includes commit time and pacing. The first frame is excluded from steady-state stage statistics when multiple frames exist.

## Delayed labels

The model sees the transformed image. Ground truth is used only after the release gate to produce a performance observation. At logical sequence `s + delay`, the transaction records release time and the corresponding inference's TP, FP, FN and missed-box fraction. Matching sorts predictions by confidence and assigns each to at most one unmatched same-class ground-truth box at IoU ≥0.50. Negatives have a null missed fraction. Events released after the consumer's as-of sequence or time are unavailable to that consumer. A replay that ends before a label is due leaves that tail pending. No per-image AP is averaged.

## Verification procedure

Use regular PowerShell for Docker operations if this session cannot see the daemon.

```powershell
docker compose build migrate api worker frontend
docker compose run --rm --no-deps migrate
docker compose up -d --no-deps --wait --wait-timeout 120 api worker frontend
docker compose exec -T api python -m pytest -q
docker compose exec -T api ruff check .
docker compose exec -T frontend npm run build
python scripts/verify_p3.py --origin http://localhost:5174
```

If the worker cannot download the official encoder weights, place `mobilenet_v3_small-047dcff4.pth` from the Torchvision weights URL under `data/p2/encoder`. Do not substitute random weights. The verification script creates a stable reference, exercises pause/resume on a 24-frame replay, runs a matched brightness shift, verifies real encoder reproducibility and delayed label state, and writes measured results to the ignored `data/p3/live-verification.json`. Use a new output path for re-runs. The scripts do not activate model versions.

Open the dashboard on port 5174. In Replay, select a completed verification session and inspect the prediction overlay, frame order, model ID, latency and label status. In Monitoring, confirm the 117-frame reference and the signal traces. Verify the production build separately from browser rendering. The first preview image can be regenerated from its immutable source and transform without using model or label data.


## Measured live result

The owner-side PostgreSQL migration and service deployment exposed the P3 API. The real reference worker processed 117 disjoint stable development frames, and the stable and abrupt-brightness runs each processed all 24 ordered frames with YOLO11n version 1 at generation 1. Phase 2 model version 2 stayed inactive. The reference statistics were reproduced from the 117 persisted events. Across the matched replay, the eight unchanged frames had bit-identical frozen embeddings. After the shift onset, paired luminance fell by a median 0.226 and mapped embedding distance between corresponding images rose to a median 0.0171. The benchmark supports using the frozen MobileNetV3-Small encoder alongside the cheaper luminance signal. This one controlled case does not establish feature sensitivity for all shifts.

The live encoder checksum is `047dcff4addef86ea5bc2eff13c9614dc11f47ab1160d0a71a25e7db994f4e1f`. All embeddings had 576 finite values. The delay-3 runs released labels for frames 1–21 at their scheduled frontier and left frames 22–24 pending. Actual release timestamps were checked against the timestamp of the frame that made each label due. The stable run generated nine genuine boxes and the shifted run eight. The stable run passed pause/resume without advancing while paused, and all six scenarios reproduced their plans offline on the frozen development manifest.

| Run | Frames | Requested FPS | Observed FPS | Decode/transform p50/p95 ms | YOLO wall p50/p95 ms | Encoder p50/p95 ms | Scalar calculation p50/p95 ms | DB flush p50/p95 ms | Whole frame through flush p50/p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Stable reference | 117 | 2.0 | 1.84 | 89.6 / 219.0 | 153.4 / 306.3 | 16.4 / 34.1 | 12.1 / 24.4 | 8.2 / 14.7 | 296.0 / 560.6 |
| Stable replay with pause/resume | 24 | 2.0 | 1.82 | 91.5 / 124.9 | 125.5 / 209.9 | 14.8 / 24.1 | 11.8 / 16.0 | 7.0 / 11.5 | 258.2 / 388.8 |
| Abrupt brightness | 24 | 2.0 | 1.80 | 73.2 / 159.0 | 134.7 / 268.4 | 15.1 / 22.4 | 11.2 / 15.4 | 7.2 / 10.8 | 247.4 / 484.4 |
| Stable lower-rate check | 24 | 1.5 | 1.41 | 69.9 / 125.9 | 146.9 / 197.8 | 17.9 / 23.7 | 13.0 / 17.2 | 8.2 / 10.6 | 262.7 / 347.3 |

The owner approved 1.5 FPS as the default configured rate for new replays. The API and UI defaults are both 1.5 FPS. The live check observed about 1.4 FPS at that setting. Historical 2 FPS comparison runs retain their original configuration. No observations were dropped. Rates include pacing, commits and any session pauses. Short runs and Windows-to-container storage overhead limit generalization. The raw evidence is in `data/p3/live-verification.json`, `data/p3/signal-verification.json` and `data/p3/achievable-rate.json`.

Python and JSX syntax checks and an in-memory SQLite upgrade through revision `0003_replay` passed. The local session cannot execute the Docker-hosted pytest or frontend production build commands. The owner-run suite passed all 15 tests in 7.64 seconds. The 109 warnings are the existing 108 Pillow getdata and one Starlette/AnyIO deprecation, recorded in the [backlog](BACKLOG.md). The Vite production build succeeded in 2.12 seconds. Both built assets returned HTTP 200, and the JavaScript contains the P3 workspaces.

The remaining four scenarios ran through the deployed frontend proxy, with 12 genuine version-1 observations each. The gradual brightness ramp followed its frozen factors. Contrast started at the configured boundary. Class mix produced six target-positive images in the eight-frame shifted segment and zero in the prefix. Fabric appearance used disjoint capture-proxy groups across its boundary. Each run released nine labels and kept three pending. A separate live stop check stopped after frame one and did not advance again. A final-scoring replay request returned HTTP 422 before a session was created. Evidence is in `data/p3/remaining-scenarios.json`.

**P3 readiness: PASS.** The owner manually verified the Replay and Monitoring workspaces, including prediction overlays, model version, latency, progress, delayed label status, reference details, and signal charts, and formally approved P3. The live frontend proxy, frame PNG, prediction payload, signal payload and production bundles were verified programmatically. The reference and simulation plans remain persisted. A local closeout snapshot of the verified plans and reference is stored at `data/p3/closeout-evidence.json`. P4 requires a separate implementation prompt.

Nonblocking P3 limitations include capture-proxy group uncertainty, limited development cohort size, and sensitivity demonstrated for one matched brightness experiment rather than all appearance shifts. Last frames may remain unlabelled when their scheduled release lies beyond the session. P3 releases audit labels at a simulated logical frontier and does not estimate real labelling delays. The Celery worker processes one session at a time. Storage and persistence affect replay throughput. The 109 existing dependency deprecations are tracked in the maintenance backlog.
