# P5 adaptation verification

**PASS. The owner officially approved P5** after completing the final runtime verification and all nine manual Adaptation dashboard checks.

## Measured development and synthetic cases

The read-only decision matrix used 18 genuine short and longer development traces persisted in the P4 revision report, the frozen development group metadata and the approved Page-Hinkley/LabelAudit interpretation. It did not load protected cohorts or release adaptation samples. Run it with `python -m texdrift.adaptation_verification`; the observed report is stored locally at `data/p5/decision-matrix.json`.

| Evidence | Cases | Recommendation and rationale |
|---|---:|---|
| Independently operational LabelAudit | 4 | Collect labels. Stable seed 17 and contrast seed 17 had 32 released audit images across five groups. Class mix seed 71 and fabric appearance seed 71 had 52 across four and five groups. None reached ten distinct groups or had released adaptation data. |
| Confirmed Page-Hinkley brightness | 6 | Collect labels. Visual evidence justifies investigation and provides no sufficient measured performance basis for training. |
| No open operational confirmation | 8 | Retain the incumbent. Comparator-only detections cannot supply operational evidence. |

The stable seed-17 episode is a below-reference performance measurement. It is not evidence that a scheduled drift caused the deterioration. The 18 runs reuse capture-proxy groups and are not independent samples. P5 did not train, alter deployment, spend GPU/CPU budgets or release labels.

| Synthetic decision case | Outcome | Reason |
|---|---|---|
| Supported deterioration, 72 audit images/14 groups, 205 released adaptation images and 60 T4 minutes | Fine-tune | Eligible at 4.41 GPU minutes and 1.13 CPU minutes of validation proxy. |
| Identical evidence and adaptation inputs, zero T4 minutes | Blocked, retain | Additional labels do not solve a compute-cap constraint. |
| Identical evidence, local CPU venue | Blocked, retain | CPU smoke timing does not establish the cost of 640px training. |
| Independent rejected comparable fine-tune, more than one affected class, sufficient data and 60 T4 minutes | Full retrain | Gates met and estimated workload is 29.07 GPU minutes with the same CPU proxy. |
| Insufficient comparable audit groups | Collect labels | Below-reference recall alone does not fulfill representative support. |
| Threshold-specific evidence absent or fit cost unmeasured | Recalibration ineligible | Requires separate diagnostic and measured fit-cost anchor. |

GPU and CPU estimates are planning values. Neither synthetic result demonstrates savings, recovery or causation. The local P2 cost records and artifact checksums are preserved.

## Runtime and manual verification

The owner built all four Docker images, ran the migration without a reported error and confirmed healthy services. Dependency and Ruff checks passed. Two runs of pytest each reported **35 passed, 1 failed and 109 existing deprecation warnings**. The failure was the idempotency and stale-approval test. Its mock returned aggregate support without the released-sample identities used for duplicate checks. The normal loader always emitted that list, even with zero grants.

The correction derives aggregate image, group and box counts from timestamped released sample identities. Evaluation rejects missing or inconsistent provenance, and approval rechecks the pinned snapshot against the as-of ledger. The test now exercises the real loader with a temporary fixture database, including late grants, an identical retry, invalid evidence, an approval against changed provenance, and a stale deployment. Six direct policy and evidence checks passed locally, including malformed aggregate, duplicate and future-release cases. Direct execution of the corrected handlers with real SQLite also passed the idempotency, cutoff and stale-approval assertions. That run exercised database persistence without FastAPI routing or PostgreSQL. The archived development run remains 10 collect-label recommendations and eight retentions.

Before the corrected image was deployed, the live P5 API evaluated two genuine 24-frame replays with 20 visible audit images each. Both returned retain and identical responses on retry. The approved-policy replay was `b9d1a3b0-31d0-4c80-a4c7-460822aa1bfc`. Both responses had 247 unreleased adaptation images, an explicit empty released-sample list and zero support counts. No labels were released. The live model was YOLO11n v1, generation 1, and the frozen P4 policy remained active.

| Final owner verification | Result |
|---|---|
| API image rebuild and container | Rebuild successful. Container healthy. |
| Python dependencies | No broken requirements. |
| Ruff | All checks passed. |
| Adaptation-specific tests | 8 passed in 2.62 s. |
| Full backend regression | 37 passed in 5.45 s. |
| Alembic | `0005_adaptation (head)`. |
| Frontend production build | Passed in 1.38 s. |
| Adaptation dashboard | All nine manual checks passed. |

The 109 existing deprecation warnings are nonblocking and tracked in the [backlog](BACKLOG.md). Live checks confirmed YOLO11n v1 active at generation 1, v2 registered and inactive, and `p4-operational-v1` unchanged. No label grants, compute spending or reservations were recorded during verification.

From regular PowerShell in the repository:

```powershell
docker compose build api
docker compose up -d --no-deps --wait --wait-timeout 120 api
docker compose exec -T api python -m pip check
docker compose exec -T api ruff check .
docker compose exec -T api python -m pytest -q tests/test_adaptation.py
docker compose exec -T api python -m pytest -q
docker compose exec -T frontend npm run build
docker compose exec -T api alembic current # Expected: 0005_adaptation (head)

$api = 'http://localhost:8000/api/v1'
Invoke-RestMethod "$api/adaptation/policy" | Select-Object id,version,mode
Invoke-RestMethod "$api/adaptation/budgets" | ConvertTo-Json -Depth 6
Invoke-RestMethod "$api/drift/policy" | Select-Object id,policy,comparators,label_audit_operational
Invoke-RestMethod "$api/models" | Select-Object active_id,generation
$sessions = Invoke-RestMethod "$api/replay/sessions"
$session = $sessions | Where-Object { $_.reference_id -and $_.position -gt 0 -and $_.status -eq 'complete' } | Select-Object -First 1
if (-not $session) { throw 'Complete a reference-bound development replay first.' }
Invoke-RestMethod -Method Post "$api/drift/sessions/$($session.id)/refresh" | Select-Object session_id,processed,policy,policy_id
$url = "$api/adaptation/sessions/$($session.id)/evaluate"
$first = Invoke-RestMethod -Method Post $url
$second = Invoke-RestMethod -Method Post $url
if ($first.id -ne $second.id) { throw 'Decision retry created a duplicate.' }
$first | Select-Object id,frontier,selected_action,state,explanation,model | ConvertTo-Json -Depth 6
Invoke-RestMethod "$api/adaptation/decisions/$($first.id)" | Select-Object id,model,budget,selected_action,approval
```

For exact offline replay of the measured development matrix (no database changes):

```powershell
docker compose run --rm --no-deps worker python -m texdrift.adaptation_verification --archive /models/drift-revision/drift-experiment.json --development-manifest /artifacts/5cddfde7-a927-4212-9d09-2450c8b3e2c6/development.json
```

In the Adaptation workspace at `http://localhost:5174`, pick a completed replay and evaluate it. Check the active version and generation, decision frontier, associated evidence and rejected action reasons. A replay still processing can advance between the monitoring refresh and decision request; use a completed or paused replay for clean verification. Re-evaluate at the same frontier and inspect the returned decision in history. Check that approval, execution, validation and deployment are separate states. Do not grant adaptation labels or approve a real intervention simply to verify P5.

None of the 18 genuine P4 development traces qualified for model training. Establishing a genuinely eligible adaptation case remains a P6 prerequisite. P6 requires separate owner authorization and an intervention approved against the current model, pinned data and a resource reservation. P6 must add a verified job claim, checkpoint handling, independent validation, actual resource receipts and deployment controls. Protected P8 data remain unopened.
