# P2 YOLO baseline verification

P2 uses the live verified FabriD v5 record `5cddfde7-a927-4212-9d09-2450c8b3e2c6`. The training ZIP contains exactly the frozen seed-42 train and training-validation cohorts. It includes 1,373 train images (413 negatives, 1,737 boxes) and 374 validation images (80 negatives, 800 boxes), their labels, two frozen manifests and the dataset configuration. No other cohort is exported. The class IDs are 0 Needle Mark Defect, 1 hole Defect, 2 missing yarn Defect and 3 stain Defect.

The prepared `data/p2/fabrid-v5-training.zip` has SHA-256 `ab584a6eb19b365f6d7b35725a72b9a0ad8b50ffa37750b75cd266dadb4955c2`. Keep the exported ZIP in place until the external run is imported. It is generated data and stays outside Git. The exporter checks both frozen manifest hashes, each image checksum, label agreement, and disjoint group assignments.

## Colab first

1. Upload the prepared ZIP to the root of My Drive as `fabrid-v5-training.zip`.
2. Open [TexDrift_P2_Colab.ipynb](../scripts/TexDrift_P2_Colab.ipynb). Select Runtime → Change runtime type → GPU. The default CUDA wheel target is 12.6. Run cells in order and authorize Drive access.
3. The notebook first checks the GPU and runs one real 320px smoke epoch on 32 train and 24 validation images, preserving all classes and negatives. It then runs the independent full transfer-learning job from official YOLO11n weights at 640px, batch 8, seed 42 and up to 30 epochs. Reduce batch if GPU memory is insufficient. Use a fresh output directory when restarting from scratch.
4. The last cell saves and downloads `texdrift-yolo11n-results.zip`. Keep the full run ZIP in `data/p2`. On Kaggle, upload the same training bundle as a private input, copy the notebook to a GPU session, replace the Drive path and save the result in the working directory. Both workflows require network access for packages and official pretrained weights.
5. The workflow exports best and last checkpoints, CSV, training arguments, epoch log, validation metrics and confusion matrix, and hashes, software versions, runtime and device. The result archive contains no dataset images. Keep the checkpoint trusted, since native PyTorch loading may execute code.

## Local CPU and service verification

From regular PowerShell with Docker access:

```powershell
docker compose build migrate api worker
docker compose run --rm --no-deps worker python -m texdrift.yolo_pipeline benchmark /models/fabrid-v5-training.zip /models/cpu-benchmark --samples 24 --threads 2
docker compose run --rm --no-deps worker python -m texdrift.yolo_pipeline train /models/fabrid-v5-training.zip /models/cpu-smoke --smoke --epochs 1 --imgsz 320 --batch 4
docker compose run --rm --no-deps migrate
docker compose up -d --no-deps --wait api worker
docker compose build frontend
docker compose up -d --no-deps frontend
docker compose exec -T api python -m pytest -q
docker compose exec -T api ruff check .
docker compose exec -T frontend npm run build
```

The benchmark times both 320px and 640px on the same deterministic 24 batch-one images after three warm-ups per setting. It records load time, warm-ups, median and p95, FPS, process CPU utilization and sampled RSS. Read `data/p2/cpu-benchmark/benchmark.json` before selecting `YOLO_INFERENCE_SIZE`. The recommendation keeps 640 when p95 meets 500 ms and otherwise proposes 320 with the measured budget status. The pretrained COCO checkpoint yields runtime data only.

If GPU is unavailable, the smoke command verifies the real data path with modest CPU work. The Training UI can also submit a longer CPU run. Uncheck Smoke and use the full frozen data after measuring epoch duration. On an interrupted CLI run, resume with the same output directory and the trusted `fit/weights/last.pt` saved before optimizer stripping, if available. Use fresh benchmark and output directories for repeat runs.

In Training, select the owner-generated full result ZIP and confirm trust. The worker checks manifest lineage, exact archive members, checkpoint SHA-256, YOLO11n architecture and class mapping. It recomputes metrics on the full 374-image train-validation cohort using local CPU, with confidence 0.001 for AP and IoU 0.7 for NMS. It counts false positives on valid negatives at confidence 0.25, records latency and saves the confusion matrix. The UI labels imported training progress and local validation separately. A smoke run cannot become active.

In Model registry, compare the local overall and per-class scores, confirm the MLflow run and model version, then activate the registered baseline. Activation uses the PostgreSQL deployment record. In Inspection, run a representative dataset sample, a user upload and a defect-free image. Confirm the model version and confidence beside the prediction overlay. A defect-free ground truth sample can still receive false-positive predictions. Compare against dataset annotations in the Datasets workspace.

## Evidence in this workspace

The portable archive passed ZIP CRC, member allowlist, per-image digest, YOLO labels, exact class mapping and partition-disjointness verification. The prepared reduced sample covered all classes and retained negatives. The P1-to-P2 Alembic migration and deployment singleton passed in-memory SQLite. Python compiled, the JSX parsed and Docker Compose configuration parsed.

Docker engine access is denied in this session, and the local pretrained-weight download failed to connect to GitHub. Owner-side CPU and Colab artifacts are now available. See the execution evidence below. The rebuilt P2 services are required for local evaluation, registration and inference. P1's prior six-test pass predates P2 and does not count as a P2 regression run.


## Owner-run execution evidence

The owner used direct Colab upload and download after Drive mounting failed. To reproduce that workflow, upload the ZIP using the Colab Files sidebar, set the notebook bundle path to `/content/fabrid-v5-training.zip`, keep the texdrift package directory setup, and use the last cell download call without copying to Drive. The verified result archive completed 30 epochs at 640px, batch 8, seed 42 on a Tesla T4. Training took 1,517.50 s. The ZIP passed CRC, the expected member list, all artifact SHA-256 checks, the class mapping and both frozen manifests. The training-bundle digest and the pretrained checkpoint digest match the local records. The full best checkpoint SHA-256 is `c04bb66293937ad5bf496d8b7104e554699cdb460dcaa89409a84805872e1434`. The best observed training-validation mAP@50 was 0.1361 at epoch 29. Training and validation box loss ended at 1.68575 and 2.45054. These are Colab measurements on the training-validation cohort.

| Colab validation | Precision | Recall | mAP@50 | mAP@50:95 |
|---|---:|---:|---:|---:|
| Overall | 0.2344 | 0.2065 | 0.1358 | 0.0492 |
| Needle mark | 0.2867 | 0.0972 | 0.0743 | 0.0170 |
| Hole | 0.3019 | 0.2069 | 0.1622 | 0.0610 |
| Missing yarn | 0.0901 | 0.2336 | 0.0636 | 0.0210 |
| Stain | 0.2589 | 0.2881 | 0.2433 | 0.0980 |

Colab predicted six false-positive boxes on four of 80 negative validation images at confidence 0.25. Performance is weak, especially needle-mark recall and missing-yarn precision. These results support a research baseline and do not establish production fitness. Local recomputation remains a separate verification step.

| CPU input | Load (s) | First warm-up (ms) | Median (ms) | P95 (ms) | FPS | RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| 320 | 1.959 | 5,370.4 | 69.9 | 129.5 | 12.82 | 387.7 |
| 640 | 0.703 | 313.7 | 101.2 | 178.3 | 9.14 | 472.4 |

The benchmark used the official pretrained YOLO11n checkpoint, 24 shared images, WSL2, CPU PyTorch 2.7.1, Ultralytics 8.3.161, a two-thread setting, and 16 logical CPUs visible to the container. Process CPU was 718.7% and 748.6% at 320 and 640 respectively, where 100% represents one logical CPU. Warm-up and RSS are affected by measurement order. Use 640px provisionally for deployed inference. The one-epoch CPU smoke run completed in 43.35 s at 320px, with zero mAP on 24 validation images. It remains ineligible for baseline activation.

### Resume service-backed verification

The P1 API remained live during this checkpoint and returned HTTP 404 for the P2 training route. Docker engine access was denied to this session. After the Docker rebuild and migration above, check that `GET http://localhost:8000/api/v1/training` returns HTTP 200.

If the session has not already submitted the verified full run, submit it from the Training workspace or use the following PowerShell command. Use the full result ZIP above and leave the smoke run inactive.

```powershell
curl.exe -fsS -F "trusted=true" -F "file=@data/p2/texdrift-yolo11n-results.zip" http://localhost:8000/api/v1/training/import
Invoke-RestMethod http://localhost:8000/api/v1/training
```

Poll the returned run ID until it reaches `validated` and record its local metrics and MLflow identifiers. Confirm its best checkpoint checksum matches the full GPU run and activate that ID in Model registry. Verify a permitted textile sample and a genuine upload through the Inspection workspace, including the 640px setting, model version, latency and prediction overlay. Keep the model inactive if local validation or registration fails. P2 stays open until these service checks and the P2 test suite pass.

## Live P2 verification result

The owner rebuilt and deployed P2, completed the PostgreSQL migration, and reported **11 pytest tests passed** in 5.83 seconds. The 109 warnings match the existing Starlette/AnyIO and Pillow deprecations. Vite built successfully in 1.95 seconds. I fetched both emitted production assets through port 5174 and verified the P2 API through the frontend proxy.

The worker imported the full GPU run as `ca728292-0319-47b4-857c-71697a781f70` and recomputed validation on all 374 frozen training-validation images, using CPU at 640px, batch 4, evaluation confidence 0.001 and NMS IoU 0.7.

| Local CPU validation | Precision | Recall | mAP@50 | mAP@50:95 |
|---|---:|---:|---:|---:|
| Overall | 0.2353 | 0.2103 | 0.1358 | 0.0491 |
| Needle mark | 0.2909 | 0.1025 | 0.0746 | 0.0170 |
| Hole | 0.3102 | 0.2171 | 0.1607 | 0.0600 |
| Missing yarn | 0.0846 | 0.2336 | 0.0632 | 0.0207 |
| Stain | 0.2555 | 0.2881 | 0.2448 | 0.0988 |

There were six false-positive boxes on four of 80 defect-free images at confidence 0.25. The confusion matrix was verified through the frontend proxy. MLflow registered `TexDrift-YOLO11n` version `1` with status READY and run ID `96e16479498b40aba3b716c8e6c02ee8`. I downloaded the logged checkpoint and independently verified its SHA-256 matched the imported artifact. PostgreSQL activated that same model at deployment generation 1. The CPU smoke model was not activated.

The active model handled both dataset and multipart upload requests through port 5174. Validation sample `a79ba34dcc54e12550f93e1f` returned five stain predictions through both routes with identical boxes and scores. Another sample returned an empty prediction list. A final-scoring sample request returned HTTP 404. On 24 warmed, sequential frontend-proxied requests, model inference reported p50 112.9 ms and p95 162.0 ms at 640px. The first inference in a fresh process took about 3.86 seconds. The app and model were verified through HTTP, with owner browser rendering of the overlay available as a final manual spot-check.

MLflow 3.8.1's individual model-version detail endpoint returns HTTP 400 with the current PostgreSQL driver because it binds the version as text when comparing against an integer column. Registry search, registered-model lookup, tracked run access, checkpoint download and TexDrift activation work. Use registry search or the TexDrift registry view for this baseline.

**Readiness recommendation: PASS for the verified P2 workflow.** The low accuracy is a documented research limitation. P3 and any commit require separate owner approval.

## P2 refinement result

The candidate ZIP arrived under `data/p2/verified-colab-archive`. Its SHA-256 is `3c152d04af6ae950bb584a116e835792a9c438b0b26d867bf1f13d47a5172f76`. CRC, every declared artifact digest, the version-1 parent checksum and run ID, the four-class mapping, both frozen manifest digests and the training bundle digest passed. The 3,497-member training bundle contained only the configuration, two approved manifests, and their images and labels. Resolved arguments and the 20-epoch CSV matched the approved AdamW run at 640px, batch 8, LR 0.0003, mosaic 0, scale 0.15 and translate 0.05, with resume disabled.

Run `7f8b8ee7-931e-4e2e-bd89-a6de2386245d` passed local validation and was registered as `TexDrift-YOLO11n` version 2 under MLflow run `6c00c65fcd394a74afc9854d65bcb1b6`. I verified the SHA-256 of both checkpoint downloads. Version 2 has checkpoint digest `1e312fc9f7d9b05630225faec68658a3b80b832d36dbcf9cd93a13342a341ef6`. Version 1 stayed active at generation 1. No protected labels were accessed.

Both validations used all 374 training-validation images at 640px, batch 4, confidence 0.001 for AP, NMS IoU 0.7, and confidence 0.25 for the 80 negative-image checks. The candidate precision was 0.3465 versus 0.2353, recall 0.2153 versus 0.2103, mAP@50 0.1524 versus 0.1358, and mAP@50:95 0.0568 versus 0.0491. Needle-mark recall improved from 0.1025 to 0.1453 and missing-yarn precision from 0.0846 to 0.1187. Hole recall fell from 0.2171 to 0.1839. Predicted boxes on defect-free images fell from six to two, and affected images from four to two. The refinement consumed 885.19 seconds (0.246 device-hours) on a Tesla T4 in addition to the 1,517.50-second baseline run (0.422 device-hours). These are measured elapsed device times, with no monetary cost calculation.

The frozen primary gate failed: mAP@50:95 increased by 0.00765 against the required 0.01000. The mAP@50 guard, precision and recall guards, priority-class gate and defect-free gate passed. The 24-image paired CPU benchmark passed its latency gate. Version 1 measured 114.80 ms median and 222.90 ms p95. Version 2 measured 116.53 ms median and 258.73 ms p95 (+35.84 ms, +16.08%, under 278.62 ms and 500 ms). The frozen comparison report is stored at `data/p2/refinement-comparison.json`. Live regression checks passed for the two registry entries, version-2 confusion matrix, restricted sample routes and 640px version-1 inference. **Retain version 1.** The primary gate alone failed. P2 is ready for owner closeout with version 1. The owner reran the full suite after comparison. All 11 tests passed in 5.32 seconds with 109 existing dependency warnings. The comparator also reported a nonblocking Ultralytics config directory fallback to /tmp.

## Owner approval and model disposition

The owner formally approved P2 and accepted the predefined selection result. TexDrift-YOLO11n version 1 remains the active baseline at PostgreSQL deployment generation 1. Version 2 remains registered and inactive. Its improved precision, mAP@50, priority-class metrics and negative-image performance did not clear the primary selection gate. Local mAP@50:95 improved by 0.00765, below the required 0.01000. The owner rejected promotion on that basis and retained the original baseline.

Keep the version-2 MLflow run `6c00c65fcd394a74afc9854d65bcb1b6` and its checkpoints, training logs, lineage and CPU evaluation artifacts. The local run `7f8b8ee7-931e-4e2e-bd89-a6de2386245d` and `data/p2/refinement-comparison.json` preserve the paired latency, metric gates, rejection rationale and incremental training cost of 885.19 Tesla T4 seconds (0.246 device-hours). The observed improvements and failed gate provide a concrete later case for cost-aware adaptation and candidate validation. Baseline accuracy remains a documented research limitation.

The MLflow version-detail endpoint issue and existing dependency warnings remain [nonblocking backlog items](BACKLOG.md). P3 requires a separate implementation prompt.
