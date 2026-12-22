# P9 automated lifecycle verification

## Engineering implementation

GitHub Actions runs dependency checks, Ruff, migration, tests, the frontend build and both application image builds. Only successful pushes to main publish commit-addressed backend and frontend images. The backend image is shared by API, migration and worker. The release frontend serves built assets and proxies the API. Delivery is automatic. Deployment is owner-triggered. [GitHub container publishing](https://docs.github.com/en/actions/tutorials/publish-packages/publish-docker-images)

The release script verifies the revision label, pins pulled image digests, verifies migration lineage and service health, and records the running version in ignored `data/deployment/application.json`. It preserves existing PostgreSQL, RabbitMQ, MLflow and artifact storage. Application rollback requires the previous recorded release to support the current schema head. It issues no schema downgrade. The first release has no recorded previous GHCR release.

The CPU worker commits one execution intent and reservation before RabbitMQ dispatch. A database claim prevents duplicate fitting. The worker verifies the pinned checkpoint and package, launches an actual bounded YOLO subprocess, and passes its artifacts through the existing independent evaluator and MLflow path. Normal failures and timeouts settle measured work. If a host dies before persisting measurements, the running claim and reservation stay in place for operator review. The job does not automatically refit or assume zero cost. Colab remains semi-automated. [Celery worker time limits](https://docs.celeryq.dev/en/stable/userguide/workers.html#time-limits)

Promotion requires explicit separate approval, all frozen gates, a matching active generation and checkpoint preflight. Rollback advances generation again. Isolated lifecycle fixtures exercise model switching and cache refresh. Live redeployment requires a passing genuine candidate and separate approval.

## Proposed CPU research workload

| Item | Proposal |
| --- | --- |
| Parent | Active YOLO11n v1, generation 1 |
| Training | 16 already released adaptation images and 16 deterministic historical rehearsal images |
| Internal validation | 24 deterministic original train-validation images |
| Independent validation | Existing paired 365-image promotion protocol at 640 px |
| Fit | One epoch, 320 px, batch 4, two Torch CPU threads, seed 42, fresh AdamW at 0.0003 |
| Estimated CPU time | 205–280 seconds |
| Fit and internal validation timeout | 120 seconds |
| Fit plus independent validation deadline | 360 seconds |
| Requested reservation | 6 CPU minutes, zero GPU minutes and zero new labels |

The estimate combines the measured P2 43.35 s CPU smoke workload, P6's measured 158.94 s independent CPU evaluation, and some allowance for startup and workload variation. It is a planning range. Registry I/O follows the timed scoring work. P5 eligibility and thresholds are preserved. This operator-initiated experiment is separate from policy-driven adaptation and P8.

After verifying the stack, prepare the draft. This reserves nothing and starts no training.

```powershell
$base = 'http://localhost:8000/api/v1/adaptation/research/cpu'
$draft = Invoke-RestMethod -Method Post "$base/prepare"
$draft | Select-Object contract_sha256,@{n='package_sha256';e={$_.job.package.sha256}},@{n='state';e={$_.job.state}}
Invoke-RestMethod $base
```

Share the draft hashes for specific execution approval. Leave `TEXDRIFT_CPU_AUTHORIZATION` unset until the owner approves the package hashes and reservation. After approval, set the authorization locally in the Compose environment and recreate the API with the same application version. Submit the approval once. An identical submission is safe when retrying dispatch after a broker error.

```powershell
$body = @{authorization_id='<approved authorization ID>';contract_sha256=$draft.contract_sha256;package_sha256=$draft.job.package.sha256} | ConvertTo-Json
Invoke-RestMethod -Method Post "$base/execute" -ContentType application/json -Body $body
Invoke-RestMethod $base
```

## Owner-side runtime verification

These checks start no training.

```powershell
docker compose build api worker frontend
docker compose up -d --no-deps --wait api worker frontend
docker compose exec -T api alembic current
docker compose exec -T api python -m pip check
docker compose exec -T api python -m ruff check .
docker compose exec -T api python -m pytest -q tests/test_cpu_jobs.py tests/test_model_api.py tests/test_adaptation_jobs.py
docker compose exec -T api python -m pytest -q
docker compose exec -T frontend npm run build
Invoke-RestMethod http://localhost:8000/version
Invoke-RestMethod http://localhost:8000/api/v1/adaptation/research/cpu
```

After CI and publication pass for the approved commit, authenticate to GHCR locally if the packages are private.

```powershell
.\scripts\Deploy-TexDrift.ps1 -Commit '<full 40-character approved Git SHA>'
Get-Content data/deployment/application.json
Invoke-RestMethod http://localhost:8000/version
# Same-schema rollback after two verified releases:
.\scripts\Deploy-TexDrift.ps1 -Rollback
```

Verify v1 at generation 1, the preserved v3 rejection, the CPU job status and separate measured resource display in Adaptation, and the deployment history in the registry. Leave v2 and v3 inactive.

## Status

Local checks passed for Python, JSX, YAML and PowerShell syntax, release Compose configuration, frozen protocol hashes, and isolated SQLite worker cases for acceptance, rejection, timeout and stale deployment. The SQLite cases used training and registry test doubles. The committed P4 JSON had previously been LF-normalized while the frozen P8 hash used the original CRLF bytes. The file-specific Git rule preserves the original bytes without changing the policy configuration. The owner verified healthy containers, Alembic 0008_deployment_history, pip check and Ruff. Focused tests passed 16/16, the full suite passed 57/57 in 8.54 s, and the frontend production build passed in 1.66 s. This session cannot reach the Docker daemon. P8 was not rerun. The active model remains v1 at generation 1.

When the owner approves committing P9, explicitly stage both `.gitattributes` and `backend/texdrift/drift_policy_p4.json`. Confirm that the staged P4 blob matches the original working-tree bytes. Git can report no stat change for the file when only its checkout attributes have changed.

```powershell
$p = 'backend/texdrift/drift_policy_p4.json'
git add -- .gitattributes
git add --renormalize -- $p
if ((git rev-parse ":$p") -ne (git hash-object --no-filters $p)) { throw 'Staged P4 bytes differ' }
```

## Approved live CPU experiment

The owner approved job `3c924697-6459-59f5-aa24-d7df68477c75` for 6 CPU minutes, zero GPU minutes and zero additional labels. The live draft reported `operator_research` and `ready`. The contract SHA-256 was `d0d88b84efef2758f909327838a8c628f561fa6bdf1ede3c3758104332a0511d`. The package SHA-256 was `7be38b89b2059df2f09683366943b5ae7b91c8079c3185dca083d7781ba4c26a`, confirmed from the archive bytes. Immediately before submission, live capacity was 27.351 CPU minutes with zero reservations. Local Docker access is denied in the assistant session. The package also passed its ZIP CRC and every member hash. The owner recreated the API and submitted the approved hashes.

## Delivery closeout after commit approval

Review and stage only P9 sources, verification records and the frozen P4 byte-preservation rule. Keep authorization values, datasets, checkpoints and deployment records outside Git.

```powershell
git add -- .gitattributes .github backend compose.yaml compose.release.yaml docs frontend scripts/Deploy-TexDrift.ps1
git add --renormalize -- backend/texdrift/drift_policy_p4.json
git -c core.whitespace=cr-at-eol diff --cached --check
git diff --cached --stat
git diff --cached --name-only
$p = 'backend/texdrift/drift_policy_p4.json'
if ((git rev-parse ":$p") -ne (git hash-object --no-filters $p)) { throw 'Staged P4 bytes differ' }
git commit -m "feat: automate TexDrift delivery and controlled model training"
git push origin main
```

Verify the trusted-main Actions run and both GHCR image tags before the scripted deploy. Use the documented version and incumbent checks after deployment. Verify application rollback after two reviewed GHCR releases with the same schema head. Model promotion remains a separate operation.

### Measured CPU lifecycle outcome

The RabbitMQ-dispatched Celery worker completed the one-epoch research job in 224.986 s (owner worker log). The worker recorded 224.909 s wall time. Actual YOLO fit took 58.725 s, standalone internal validation took 5.755 s, and the full fit workflow took 78.535 s. Independent validation took 143.170 s. The resource receipt settled 221.705 s of CPU work (3.6951 CPU minutes), zero GPU minutes and zero labels. The unused 2.3049 CPU minutes were returned. The budget reports zero outstanding reservations and 23.656 CPU minutes available. The queue/run fixture is separate from this genuine result.

The approved 32-train/24-internal-validation package used parent v1 at generation 1, one epoch, 320 px, batch 4, two CPU threads, AdamW with learning rate 0.0003, seed 42, disabled AMP and the approved augmentation settings. Result metadata and resolved arguments agree. All seven artifact SHA-256 values and the parent checkpoint verified. The result manifest hash is `b7cc966ed50082c7dc34db277eca557c60fd27deaf6e94927b48bd0c65d424d5`. The best checkpoint hash is `1cfc1031ba835b114bf160655d5a6df376571eab69ec1086480ee3b58510f441` and the last checkpoint hash is `2f0fc9f9eb7ac2be1cbbd0bf66c54fcb914cbda116599bd06b5f6b0a5bf068b1`. The independent report hash is `4c0c32afb650bca1cc315e2311d20708061c607ec5905ba68493387283faecdf`.

MLflow independently confirmed TexDrift-YOLO11n version 4, finished run `fc79c6fc7dc74f3e987108578e30929b`, with `local_cpu`, `operator_research`, `rejected` and P8 exclusion tags. Registry readiness refers to the stored artifact. The application marks the candidate rejected and promotion unavailable. Reposting the exact terminal authorization returned the same job ID and rejected state with the same immutable receipt. The terminal retry path queues no task. V1 remains active at generation 1. This demonstrates automated **operator-initiated** CPU research training and validation. Successful policy-triggered training, performance recovery and live model redeployment remain undemonstrated.

### Independent v1 → v4 comparison

The unchanged protocol SHA-256 is `dc681ec53ccf407b80a913dd6e04522314cdf9a31cf80e78fbb8a854b47574b8`. Original and 0.55 brightness slices share 365 images and 29 groups, including 78 negatives. Precision and recall below are the ranked-metric summaries. The recall gate uses the separate fixed operating point at confidence 0.25.

| Slice and class | Precision | Recall | mAP@50 | mAP@50:95 |
| --- | ---: | ---: | ---: | ---: |
| Clean overall | 0.2737 → 0.1823 | 0.1679 → 0.0902 | 0.1216 → 0.0729 | 0.0551 → 0.0309 |
| Clean needle mark | 0.2628 → 0.2584 | 0.1509 → 0.0474 | 0.0760 → 0.0666 | 0.0205 → 0.0177 |
| Clean hole | 0.3018 → 0.1180 | 0.1412 → 0.0706 | 0.1069 → 0.0671 | 0.0401 → 0.0185 |
| Clean missing yarn | 0.1653 → 0.0569 | 0.0818 → 0.1364 | 0.0874 → 0.0324 | 0.0319 → 0.0075 |
| Clean stain | 0.3649 → 0.2961 | 0.2979 → 0.1064 | 0.2160 → 0.1256 | 0.1282 → 0.0797 |
| Shifted overall | 0.2377 → 0.2144 | 0.1686 → 0.0941 | 0.1247 → 0.0780 | 0.0593 → 0.0349 |
| Shifted needle mark | 0.2041 → 0.2561 | 0.1294 → 0.0690 | 0.0636 → 0.0729 | 0.0170 → 0.0192 |
| Shifted hole | 0.2796 → 0.1456 | 0.1412 → 0.0824 | 0.1244 → 0.0611 | 0.0500 → 0.0187 |
| Shifted missing yarn | 0.1553 → 0.0558 | 0.1273 → 0.1187 | 0.0912 → 0.0291 | 0.0300 → 0.0072 |
| Shifted stain | 0.3120 → 0.4000 | 0.2766 → 0.1064 | 0.2195 → 0.1491 | 0.1401 → 0.0947 |

Negative false-positive image rates were 9/78 → 1/78 (11.54% → 1.28%) clean and 6/78 → 1/78 (7.69% → 1.28%) shifted. The corresponding false-positive box counts were 16 → 5 and 10 → 4. Median paired CPU inference was 59.02 → 56.62 ms and P95 was 96.41 → 81.03 ms on the frozen 24 inputs.

| Frozen gate | Result | Evidence |
| --- | --- | --- |
| Independent support | PASS | 85–232 boxes and 5–11 groups per class, plus 78 negatives |
| Clean needle-mark/stain macro mAP@50:95 gain ≥0.02 | FAIL | 0.07430 → 0.04872, delta −0.02558 |
| Overall clean mAP@50:95 loss ≤0.02 | FAIL | Loss 0.02427 |
| Each supported clean class operating-recall loss ≤5 percentage points | FAIL | Losses were 11.64 needle mark, 7.06 hole, 5.45 missing yarn and 21.28 stain |
| Clean negative false-positive image-rate increase ≤5 percentage points | PASS | Rate fell by 10.26 percentage points |
| CPU P95 ≤500 ms and ≤1.2× incumbent | PASS | 81.03 ms against 96.41 ms, ratio 0.8405 |
| CPU validation within reservation | PASS | 221.705 s accounted CPU work against 360 s |

Retain v1. No model promotion was performed. The exact terminal request returned HTTP 403 after the owner-side API recreation, verifying that temporary authorization was removed. The authorization key is also absent from the local .env file.

### Owner approval and delivery handoff

The owner approved P9, including the CPU verification, v4 rejection and live application rollback. The live deployment still reports v1 at generation 1. Repository checks confirmed the actual temporary authorization value is absent from proposed source files and local environment configuration. Datasets, checkpoints, credential files and generated artifacts are excluded. A scratch Git commit preserved the original P4 and P8 SHA-256 values across checkout settings true, false and input. The production index was left unchanged.

### GHCR deployment and PowerShell 5.1 verification

The owner pulled both images for `eff55f952627df9153e68b48a1359f94acf83f66` and confirmed healthy API, worker and frontend. Live HTTP independently reported the expected release, ready status, and YOLO11n v1 at generation 1. The first script run stopped before writing the release record because native argument transport removed double quotes inside the Python version probe.

The probe now passes a single-quoted URL literal to Python. The other deploy and rollback native arguments contain no embedded double quotes. An isolated Windows PowerShell 5.1 regression used real native Python with a stubbed Docker boundary and verified argument transport, the first record and same-release retry, preservation of a legitimate previous release, and rejection of rollback without one.

On the first owner rerun, verify that the release record has the expected commit and a null previous release. For this same-release regression, also compare the running application container IDs across the retry.

```powershell
$release = 'eff55f952627df9153e68b48a1359f94acf83f66'
$before = @(docker compose ps -q api worker frontend | Sort-Object)
.\scripts\Deploy-TexDrift.ps1 -Commit $release
$after = @(docker compose ps -q api worker frontend | Sort-Object)
if (($before -join ',') -ne ($after -join ',')) { throw 'Running application containers changed' }
$record = Get-Content data/deployment/application.json -Raw | ConvertFrom-Json
if ($record.current.commit -ne $release -or $null -ne $record.previous) { throw 'Unexpected first deployment record' }
```

### Live application release and rollback closeout

GitHub Actions and GHCR publication passed for both releases. The owner deployed both by immutable GHCR image digest at Alembic schema `0008_deployment_history`.

| Release | Git commit | Backend SHA-256 image digest | Frontend SHA-256 image digest |
| --- | --- | --- | --- |
| A | `eff55f952627df9153e68b48a1359f94acf83f66` | `b1bd578d4572e6f5213e98727ba932a8e3977814248d4dee363920d186139399` | `9518b26bb5de66e16cc60e98eb683a68793741176d7cade47a211358fb2f37bb` |
| B | `bb5c4649e2e327ba63ab6bc85d7494a262daecfd` | `ab0b4def5e992098eac27340359b3362c10e33ccdad0b18e7c79f9171154e75c` | `c46a95ea40574053205661fd902f683d5ed42138ceb77f89984e49d07e15e30b` |

Live application rollback from B to A passed. API, worker and frontend were healthy, the API reported release A and readiness, and the deployment record lists A as current and B as previous at the same schema head. Application rollback restored the application image pair. Model rollback changes the active checkpoint and advances its deployment generation. This live check left YOLO11n v1 active at generation 1. Successful model promotion and rollback remain verified on isolated fixtures.
