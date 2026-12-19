# P1 verification and handoff

## Initial acquisition attempt

FabriD v5 remains the approved primary source. The official record is available through web research and lists DOI 10.17632/vncdwps24r.5 and CC BY 4.0. From this Windows workspace, curl failed with error 7 connecting to both data.mendeley.com and api.data.mendeley.com over HTTPS. The version-specific Download All endpoint also failed to connect. The owner later supplied the official archive. See the verification follow-up below for observed results. The 3,166 images, 802 negatives and 5,220 annotations are publisher metadata. The reported class counts are needle mark 2,736, hole 722, stain 898 and missing yarn 864. No OLP switch was made because acquisition and license confirmation are still pending for that fallback. [Official FabriD v5 record](https://data.mendeley.com/datasets/vncdwps24r/5)

## Run locally

```powershell
Copy-Item .env.example .env
docker compose up --build --wait --wait-timeout 120
docker compose ps -a
Invoke-RestMethod http://localhost:8000/health
Invoke-RestMethod http://localhost:8000/ready
Invoke-WebRequest http://localhost:5000/health
docker compose exec -T worker celery -A texdrift.tasks inspect ping
docker compose exec -T api python -m pytest -q
docker compose exec -T api ruff check .
docker compose exec -T frontend npm run build
```

The API readiness probe checks the migrated database table and RabbitMQ. Worker health uses Celery inspect and MLflow has its own HTTP probe. Compose config parsing returned exit 0 in this workspace. Service startup failed because both the default and Docker Desktop Linux named pipes returned access denied. The installed Windows Store Python returned access denied and Node was not on PATH. Python/React test execution and actual infrastructure health remain pending. No changes were committed.

## Acquire and inspect the archive

With network and Python access, run `python scripts/acquire_fabrid.py`. If the API download is unavailable, use Download All on the official dataset page and run `python scripts/acquire_fabrid.py --archive <official-zip>`. A ZIP already placed at `data/inbox/fabrid-v5.zip` can be extracted by running the command without arguments. The inbox receipt records compressed bytes, expanded bytes and SHA-256. The script checks available expansion space, verifies ZIP entries during extraction and extracts one level of nested ZIPs. Inspect the extracted tree before registration. The archive location and extracted tree should remain in the ignored data directory.

Identify a single canonical annotation tree from the release. Separate parallel classification, segmentation or alternate export trees to avoid counting duplicate exports. Use the deposit class index and confirm negatives. If the archive encodes additional formats beyond COCO detection boxes and YOLO boxes/polygons, document the real layout before adding a converter. Use a JSON object mapping relative source image paths to group IDs if specimen or related-image IDs can be established from the archive. Review large near-match clusters and exact duplicate label conflicts before freezing splits. No file or format inference in this guide constitutes verification of FabriD contents.

Open http://localhost:5174 and register the dataset with name, version 5, official URL, CC BY 4.0, relative inbox directory and optional archive `fabrid-v5.zip`. Select the verified format. For COCO, supply the relative JSON paths. For YOLO, supply verified class names in index order. Only enable implicit negatives when supported by source documentation or evidence. Check the generated audit, sample overlays, partition class support and archive digest. The REST API is also documented at http://localhost:8000/docs.

An invalid audit leaves no training export. Fix the source or import declaration and register a new dataset. A queued import can be dispatched again after broker recovery. For a worker interrupted mid-import check its logs, then register a fresh import. Interrupted dataset IDs are never served as ready artifacts.

## Partition and export review

The group-stratified seed defaults to 42. After the real archive audit, targets were revised to 38% train, 13% training validation, 8% development, 8% adaptation, 13% promotion, 7% final replay and 13% final scoring. The objective balances positive-group counts alongside image counts. Actual sizes depend on indivisible groups. The importer groups declared specimen identifiers, exact decoded-pixel matches and candidate difference-hash neighbors. Exact duplicates with conflicting annotations fail the audit. Review near-image clusters and missing specimen identifiers before declaring an experimental split fit for purpose. The initial export requires at least two positive groups per class in train, train validation, promotion and final score. This ingestion threshold does not replace later promotion support rules.

The public directory contains previewable train, training-validation and development samples, a stored adaptation manifest for later controlled label release, and training YOLO labels/config. The worker writes promotion, final replay and final scoring manifests/images under the separate evaluation root. The API never mounts that root and serves no protected manifests. Later training exports must mount only the training bundle; evaluator access is a distinct operational role. Partition class-support summaries are audit metadata. Freeze final partitions and the clocked release plan before model selection.

## Reduced CPU fallback

A standalone entry point is available for P2 with an audited dataset and an approved pretrained checkpoint. In a Python 3.11 or 3.12 environment, install `scripts/requirements-cpu.txt`. After the P2 benchmark and authorization, run:

```powershell
python scripts/cpu_training.py data/artifacts/<dataset-id> data/cpu-pilot --weights <approved-yolo11n-checkpoint>
```

Replace placeholders with real paths. The script emits the reduced manifests, trained checkpoint, real Ultralytics logs and overall/per-class training-validation metrics. It uses an explicit CPU device, a seeded subset capped at 128 train and 64 validation images and a short epoch budget. It does not read the promotion or final partitions. No training was run in P1.

## P2 gate

Require a verified primary archive and audit, acceptable group/class support and an inspected YOLO export. Then verify all Compose health checks and execute the automated suite. Dependency build, migrations on PostgreSQL, Celery delivery, MLflow startup, the browser workspace and real archive auditing remain unverified in the restricted workspace. Deferred frontend charting and component polish are outside the dataset readiness gate.

## FabriD v5 verification follow-up

The owner-provided archive is present in the inbox. 7-Zip tested all 9,501 members successfully. It is 884,587,288 bytes compressed and 888,465,924 bytes expanded. Local SHA-256 is `fdf35ee77c7a1c47c4af267ff0beb4a363e6ba4552ab7de155ea00ce69ee0107`. This is a local integrity receipt. A published checksum comparison was unavailable.

The archive contains a 3,166-image original tree and a separate Roboflow v10 annotated export with 3,166 JPEGs and 3,166 label files. Use the annotated export for detection. Pillow decoded both trees fully. Seven original images repeat decoded pixels under other entries. The annotated tree had zero exact decoded duplicates and 2,336 candidate difference-hash pairs. Candidate matches can include false positives. The source had 802 empty labels and 5,220 rows. Two needle-mark rows used YOLO box syntax within the polygon export. The normalized import copy represents those boxes as equivalent rectangular polygons and preserves the original ZIP. The normalized copy has zero missing or unreadable images, zero missing labels, and zero invalid converted boxes. A separate polygon check found zero degenerate or out-of-bounds rows. Counts are 2,736 needle mark, 722 hole, 864 missing yarn and 898 stain instances.

The prepared import copy is `data/inbox/fabrid-v5-normalized`. Its import payload is `data/verification/fabrid-v5-import.json`. The audit and normalization evidence is under `data/verification`. Filename-based groups use the F001–F003 prefixes, timestamp bursts with consecutive gaps of at most 30 seconds, and camera sequence gaps of at most three. The importer also merges candidate difference-hash matches. These are capture proxies, with no verified comprehensive specimen or roll identifiers. The original seed-42 allocation failed the minimum class-support gate because training validation had one hole-positive group.

### Owner terminal verification

From the repository root in PowerShell with access to Docker Desktop, run:

```powershell
docker compose up --build --wait --wait-timeout 120
docker compose ps -a
docker compose exec -T api alembic current
docker compose exec -T postgres psql -U texdrift -d texdrift -c "select version_num from alembic_version"
docker compose exec -T rabbitmq rabbitmq-diagnostics -q ping
docker compose exec -T worker celery -A texdrift.tasks inspect ping
Invoke-RestMethod http://localhost:8000/ready
Invoke-WebRequest http://localhost:5000/health
docker compose exec -T api python -m pytest -q
docker compose exec -T api ruff check .
docker compose exec -T frontend npm run build
```

Submit the prepared dataset payload once and retain its returned ID:

```powershell
$body = Get-Content data/verification/fabrid-v5-import.json -Raw
$record = Invoke-RestMethod http://localhost:8000/api/v1/datasets/import -Method Post -ContentType application/json -Body $body
Invoke-RestMethod "http://localhost:8000/api/v1/datasets/$($record.id)"
```

Poll the record to terminal status. If ready, select FabriD at http://localhost:5174 and compare the class and partition counts against the audit. Inspect positive and negative images and overlay alignment, and verify that promotion and final images are unavailable through the sample API. Check that configuration and labels exist under `data/artifacts/<dataset-id>`. Leave the services running for follow-up checks.

This session could parse Compose configuration and pass a SQLite in-memory Alembic smoke check. Docker engine access failed on both Windows named pipes. The approval policy automatically rejected the request to run Compose with elevated sandbox permissions. The service-backed migration, full automated test suite, service-backed dataset import and browser verification require an owner terminal or a session with Docker access.

### Verified offline result

The existing dataset importer materialized all 3,166 normalized FabriD images with zero validation errors. The final audit is `data/verification/fabrid-v5-final-audit.json`. The offline training bundle is `data/verification/offline-yolo`. The promotion and final manifests are separately stored under `data/evaluation/fabrid-v5-offline`. The verification script reproduced the seed-42 partition assignment, confirmed no inferred group or exact decoded image crossed partitions, and matched all 2,537 exported train/validation boxes to their source coordinates. Training and training validation contain 1,373 and 374 images respectively. Support is at least five positive groups per class in train, training validation, promotion and final scoring, and at least three in each other partition. Full counts are in `data/verification/fabrid-v5-export-verification.json`.

The grouping proxies and the three-group minimum in adaptation and replay limit confidence in small per-class differences. Treat promotion/final support as an initial study floor and retain that limitation when defining later experiments. No model was trained.

**Offline checkpoint status: FAIL pending service-backed verification at that time.** Python compilation, Compose config parsing, the in-memory SQLite migration and standalone annotation/leakage checks passed. The pytest suite did not execute because Docker access was denied and pytest was unavailable locally. The Compose services, PostgreSQL migration, Celery import, frontend build and dashboard require verification from the owner terminal or an appropriately permitted session.

### Runtime compatibility rebuild

MLflow 3.8.1 uses SQLAlchemy 2.0.45 and Alembic 1.18.1 in its own image. SQLAlchemy 2.1 removed a pool class used by this MLflow release. The build runs `pip check`, imports the pool class, and initializes an in-memory MLflow tracking store to exercise Alembic. The live PostgreSQL check below verifies the separate MLflow database. [MLflow pool compatibility](https://github.com/mlflow/mlflow/blob/master/mlflow/store/db/utils.py)

Celery and Kombu 5.7.0 use exclusive temporary control and event queues. The worker's `texdrift@<hostname>.celery.pidbox` control queue was the startup declaration implicated by error 541. The durable task queue continues to carry imports. The preferred fix keeps RabbitMQ's deprecated-feature restriction enabled. The Compose image for future broker starts defaults to RabbitMQ 4.4.2. The targeted rebuild leaves the running broker untouched. [Celery queue fix](https://github.com/celery/celery/pull/10290) [Kombu pidbox fix](https://github.com/celery/kombu/pull/2531)

Run from the same regular PowerShell and Compose project used to start the stack. Keep `FRONTEND_PORT=5174` if your local environment file overrides it. The frontend listens on port 5173 inside its container. The API uses the configured host port for both localhost and 127.0.0.1 CORS origins.

```powershell
docker compose config --quiet
docker compose build api worker mlflow
docker compose up -d --no-deps --wait --wait-timeout 120 api worker mlflow
docker compose ps -a
docker compose exec -T mlflow python -m pip check
docker compose exec -T mlflow python -c "import mlflow, sqlalchemy, alembic; print(mlflow.__version__, sqlalchemy.__version__, alembic.__version__)"
docker compose exec -T postgres psql -U texdrift -d mlflow -tAc "SELECT version_num FROM alembic_version;"
docker compose exec -T rabbitmq rabbitmq-diagnostics -q server_version
docker compose exec -T rabbitmq rabbitmqctl list_queues name durable exclusive consumers
docker compose exec -T worker celery -A texdrift.tasks inspect ping --timeout=10
Invoke-RestMethod http://localhost:5000/health
Invoke-RestMethod http://localhost:8000/ready
Invoke-RestMethod http://localhost:5174/health
curl.exe -fsS -i -X OPTIONS http://127.0.0.1:8000/api/v1/datasets/import -H "Origin: http://localhost:5174" -H "Access-Control-Request-Method: POST" -H "Access-Control-Request-Headers: content-type"
docker compose exec -T api python -m pytest -q
docker compose exec -T api ruff check .
docker compose exec -T frontend npm run build
```

Expect a worker pong, an exclusive pidbox, a durable task queue, an MLflow revision and a CORS response allowing the 5174 origin. If the targeted startup fails, capture `docker compose logs --tail 70 worker mlflow`. Then verify a live FabriD import through the API and open the dataset workspace at http://localhost:5174 as described above.

### Service-backed verification

The owner confirmed PostgreSQL, RabbitMQ, FastAPI, Celery and MLflow healthy after the rebuild. MLflow reported no broken Python requirements and PostgreSQL revision `1bd49d398cd23`. RabbitMQ reported a durable task queue and exclusive Celery control and event queues. Celery inspect reported one node and a pong. The owner-run backend suite reported **6 passed, 109 warnings in 0.91 seconds**. The warnings are Starlette/AnyIO and Pillow deprecations.

Live HTTP checks verified API readiness, MLflow health, and HTTP 200 for the frontend shell, transformed JSX and CSS on port 5174. The API accepted CORS preflights from both `http://localhost:5174` and `http://127.0.0.1:5174`. A preflight from the former port, 5173, returned 400. The app proxy answered requests against the same running API.

The service-backed FabriD import was submitted through the API and acknowledged by the worker. Record ID is `5cddfde7-a927-4212-9d09-2450c8b3e2c6`. It reached `ready`. The owner supplied the worker success log and the Vite production build output. The worker logged about 788 seconds of task execution. The API returned zero audit errors. The audit statistics, all seven partition memberships and all parsed manifest rows matched the offline verification by sample ID. Each live and offline manifest digest was recomputed against its own file. Manifest file order and newline encoding can differ across Windows and Linux. The YOLO configuration and all 1,747 train and validation label files matched the offline export, covering 2,537 boxes.

To repeat the checks in regular PowerShell, use the existing dataset record:

```powershell
$id = '5cddfde7-a927-4212-9d09-2450c8b3e2c6'
Invoke-RestMethod "http://localhost:8000/api/v1/datasets/$id"
docker compose logs --tail 30 worker
docker compose exec -T frontend npm run build
```

When the record reaches `ready`, compare its audit fields and partition assignments with the offline audit. Manifest digests can differ across Windows and Linux due to newline encoding. Validate each digest against its own manifest and compare the parsed records. In the browser on port 5174, inspect a labelled positive image and a defect-free image. Check label and box alignment and verify that promotion and final evaluation partitions are unavailable for browsing.

**Current readiness: PASS.** The owner-run Vite 7.3.1 production build succeeded in 2.29 seconds. The emitted hashed JS and CSS were retrieved through port 5174. Live frontend-proxy verification covered 36 decoded JPEG previews, 55 valid overlay boxes across all four classes, and 14 defect-free previews with empty box lists. Promotion and final-score sample requests returned HTTP 404. The owner manually verified the dashboard, class distributions, all seven partitions, aligned positive-sample boxes and class labels, and defect-free previews with no boxes. The owner confirmed all P1 acceptance criteria passed and officially approved P1. P2 remains gated on a separate implementation prompt. See the [backlog](BACKLOG.md) for nonblocking items.
