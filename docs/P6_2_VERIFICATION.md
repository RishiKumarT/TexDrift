# P6.2 exploratory adaptation execution

P6.1 engineering passed on the owner's Docker stack with 46 tests and 109 existing nonblocking warnings. P5 operational fine-tuning remains ineligible. The historical frame-52 decision stays `RETAIN_MODEL`.

The owner authorized research job `980de22c-b29a-5a15-9c86-462ae5fa67c6` with 10 T4 minutes, 6 CPU minutes and zero additional labels. The approval record is immutable and separate from the preparation contract and policy decisions. The API locks the deployment row, checks the parent, roster, current capacity and hashes, then persists one reservation. Repeating authorization returns the same receipt. Training uses the original 60 released adaptation images, 60 frozen rehearsal images and 374 train-validation images. The current active model is YOLO11n v1 at generation 1.

| Artifact | SHA-256 |
| --- | --- |
| Preparation contract | `17faa4c5ccf9073f4486128b5a49e945b416f684fc47c359a2e312e50a9a8a38` |
| Deployed training ZIP | `5b5760f7ec6e5077ba7f1181a2dea7ff85df3b3690c770a5e05e01b06311a75a` |
| Validation protocol | `dc681ec53ccf407b80a913dd6e04522314cdf9a31cf80e78fbb8a854b47574b8` |

## Execute once in Colab

1. Build the API and start it with `docker compose build api` and `docker compose up -d --no-deps --wait api`.
2. POST `/api/v1/adaptation/jobs/{id}/authorize-execution` on localhost port 8000. Download `GET /api/v1/adaptation/jobs/{id}/execution-receipt` as `execution-receipt.json` and `GET /api/v1/adaptation/jobs/{id}/package` as `training.zip`. Verify the ZIP hash above.
3. Open `scripts/TexDrift_P6_Colab.ipynb` in a fresh Colab T4 runtime. Run the cells in order. Paste the ZIP hash, upload the ZIP, upload the receipt and confirm the job ID. Download the result ZIP and its checksum file. Report a failed or interrupted run and observed duration before retrying.

## Import and validate

```powershell
docker compose build api worker frontend
if ($LASTEXITCODE) { throw 'Build failed' }
docker compose up -d --no-deps --wait api worker frontend
if ($LASTEXITCODE) { throw 'Startup failed' }
docker compose exec -T api alembic current
docker compose exec -T api python -m pip check
docker compose exec -T api python -m ruff check .
docker compose exec -T api python -m pytest -q
docker compose exec -T frontend npm run build

$id = '980de22c-b29a-5a15-9c86-462ae5fa67c6'
$zip = "data/p2/p6-research-execution/texdrift-adaptation-$id-results.zip"
$sha = (Get-Content "$zip.sha256" -Raw).Trim()
if ((Get-FileHash $zip -Algorithm SHA256).Hash.ToLower() -ne $sha) { throw 'Result ZIP hash differs' }
$root = 'http://localhost:8000/api/v1'
curl.exe --fail-with-body -F "file=@$zip" -F "sha256=$sha" -F "trusted=true" "$root/adaptation/jobs/$id/research-result"
Invoke-RestMethod "$root/adaptation/research" | Select-Object -ExpandProperty job | Select-Object state,error,research_resource_receipt
(Invoke-RestMethod "$root/training" | Where-Object id -eq $id).evidence.research_validation | ConvertTo-Json -Depth 12
Invoke-RestMethod "$root/models" | Select-Object active_id,generation
```

The result intake checks the owner-provided ZIP checksum, artifacts, execution receipt, T4 runtime, resolved training settings and 20-epoch history. The worker verifies checkpoint architecture and class mapping, measures CPU work and evaluates only the frozen 365-image promotion cohort. Clean performance is primary. The paired brightness slice is secondary. The report records per-class AP, operating recall, defect-free false positives, paired capture-group uncertainty in target macro AP and 24-image paired CPU timing. Independent promotion and final partitions are excluded from the external training ZIP. The final replay and final scoring labels stay sealed.

Research GPU use measures the elapsed workload from checkpoint load through internal validation and artifact creation before results packaging. Per-epoch validation is included in fit time. The standalone internal validation time is also recorded separately. Colab provisioning, installation and transfers are outside that elapsed timer. The local CPU timer includes checkpoint checks, independent scoring, paired timing and bootstrap, with MLflow I/O tracked outside that validation timer. A validated candidate can register as inactive. Failed quality gates prevent version registration and a valid measured GPU run still counts toward the research budget. Research does not enter policy comparison accounting.

Local checks verified Python and notebook syntax, JSX parsing, numeric IoU and operating-threshold behaviour, and the unchanged protocol digest. The live API accepted the verified owner ZIP and the worker completed independent validation. See measured results below.

## Live research result and final disposition

The accepted result ZIP SHA-256 was `3b66128911e9eaacf468efba6845678c58c4be72c506199a2712100f4ee83b7c`. The best checkpoint SHA-256 was `fb93dee14f43f6eb26770eae3d491cd8b30e435f02e00751e4630d018e97876e`. Live import checked the authorized parent, package, sample manifest, receipt and resolved 20-epoch 640px AdamW run. The Colab internal holdout measured precision 0.273, recall 0.214, mAP@50 0.155 and mAP@50:95 0.0531. These are checkpoint-selection metrics.

Independent validation used 365 promotion images across 29 capture groups, including 78 defect-free images. Each cell gives incumbent → research candidate.

| Slice | Precision | Recall | mAP@50 | mAP@50:95 |
| --- | --- | --- | --- | --- |
| Clean | 0.2737 → 0.1886 | 0.1679 → 0.1976 | 0.1216 → 0.0926 | 0.0551 → 0.0377 |
| Paired brightness | 0.2377 → 0.1612 | 0.1686 → 0.1994 | 0.1247 → 0.0840 | 0.0593 → 0.0364 |

| Frozen gate | Observed value | Result |
| --- | --- | --- |
| Independent support | Classes had 85–232 boxes and 5–11 groups each, and 78 negatives. Floors were 20 boxes, 5 groups and 30 negatives. | PASS |
| Clean needle-mark and stain macro AP@50:95 gain ≥0.02 | 0.07430 → 0.05166, delta −0.02264. Paired group 95% interval [−0.06168, +0.03406]. | FAIL |
| Overall clean AP@50:95 loss ≤0.02 | Loss 0.01740. | PASS |
| Supported clean class operating recall loss ≤5 pp | Missing-yarn recall fell from 7.27% to 1.82% (−5.45 pp). The other classes passed. | FAIL |
| Clean negative false-positive image rate increase ≤5 pp | 9/78 → 7/78, delta −2.56 pp. | PASS |
| CPU P95 ≤500 ms and ≤1.2× incumbent | 100.42 → 95.52 ms, ratio 0.951. | PASS |
| CPU validation within reservation | 158.94 seconds versus 360 seconds reserved. | PASS |

Total measured T4 workload was 171.72 seconds, including 163.24 seconds of fit and 7.02 seconds of standalone internal validation. CPU validation used 158.94 seconds. The live ledger settled 2.862 T4 and 2.649 CPU minutes, released the unused portions, and shows zero reserved compute. No additional labels were used. The policy ledger contains no research compute.

The job is rejected. The worker tracked the artifacts and full per-class report in MLflow run `70f9b9c455164a488630e7f51b889e1e`. The same run was registered separately as TexDrift-YOLO11n version 3 with rejected research provenance and P8 exclusion tags. Version 1 remains active at generation 1. The secondary brightness target-macro interval was [−0.06056, +0.01761]. The complete clean and shifted metrics are in [the local independent validation artifact](../data/p2/jobs/980de22c-b29a-5a15-9c86-462ae5fa67c6/result/local-evaluation/metrics.json).

## Verify the controlled deployment endpoints

Run after the research worker has settled the job. This applies migration `0008_deployment_history` and exercises promotion/rollback with fixtures rather than moving the live incumbent.

```powershell
docker compose build migrate api worker
if ($LASTEXITCODE) { throw 'Build failed' }
docker compose run --rm --no-deps migrate
if ($LASTEXITCODE) { throw 'Migration failed' }
docker compose up -d --no-deps --wait api worker
if ($LASTEXITCODE) { throw 'Startup failed' }
docker compose exec -T api alembic current
docker compose exec -T api python -m pip check
docker compose exec -T api python -m ruff check .
docker compose exec -T api python -m pytest -q

$root = 'http://localhost:8000/api/v1'
$job = (Invoke-RestMethod "$root/adaptation/research").job
$live = Invoke-RestMethod "$root/models"
if ($job.state -ne 'rejected' -or $live.generation -ne 1 -or $live.active_id -ne 'ca728292-0319-47b4-857c-71697a781f70') {
    throw 'Unexpected job or incumbent state'
}
$body = @{expected_active_id=$live.active_id;expected_generation=$live.generation;owner_confirmation=$true;reason='Verify rejected candidate cannot deploy'} | ConvertTo-Json
try {
    Invoke-RestMethod -Method Post "$root/models/$($job.id)/promote" -ContentType 'application/json' -Body $body
    throw 'Rejected candidate was unexpectedly accepted'
} catch {
    if (-not $_.Exception.Response -or [int]$_.Exception.Response.StatusCode -ne 409) { throw }
}
Invoke-RestMethod "$root/models/deployment/history"
Invoke-RestMethod "$root/adaptation/budgets" | Select-Object used,reserved,research,policy
```

The new lifecycle migration and full regression run remain owner-side verification items. No live promotion or rollback was performed.


## Owner-approved closeout

The owner approved rejection of research v3. Docker builds, API and worker health, Alembic `0008_deployment_history`, dependency consistency and Ruff passed. The complete backend suite passed 50 tests in 6.36 seconds with 109 existing deprecation warnings. The isolated lifecycle test verified successful fixture promotion and rollback. A live promotion attempt for rejected v3 returned HTTP 409. The live deployment remains YOLO11n v1 at generation 1, v2 is inactive, v3 is rejected, and live deployment history is empty. Successful live redeployment has not been demonstrated.
