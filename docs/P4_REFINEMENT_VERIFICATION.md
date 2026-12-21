# P4 refinement verification

The initial calibration and comparison remain in `data/p2/drift-calibration.json` and `data/p2/drift-experiment.json`. The [refinement protocol](P4_REFINEMENT.md) defines the revised signals, profiles, selection order, grouped development checks and acceptance evidence. New replay analyses use the revised code. Existing replay analysis snapshots retain the configuration with which they were created.

## Owner-run results

The revised Docker run passed 27 automated tests, dependency and Ruff checks, healthy services and the production build. Page-Hinkley matched 4/10 short and 2/5 longer shifts with zero false confirmations in either assessment. ADWIN matched none. Each assessment had two independent LabelAudit episodes. The original revised selection and reports are preserved. The [frozen policy verification](P4_POLICY_VERIFICATION.md) records the owner-approved selection revision and deployment checks.

## Evidence available before the Docker run

- The initial Docker verification passed builds, migration, dependencies, Ruff and **22 tests**, with 109 existing Pillow/Starlette deprecation warnings. Initial ADWIN matched **0/10** shifts with no false confirmations. Page-Hinkley matched **4/10**, with one false confirmation, eight false raw alarms and four other-category episodes. Delays were 11, 15, 11 and 15 frames. Analysis P50/P95 was 32.16/44.30 ms. These are initial-version results.
- A host-side direct test of the revised audit arithmetic returned no deterioration for a stable class-adjusted recall of 0.20. With 12 labelled images and 60 comparable defects, an observed recall of zero against that reference gave a 0.20 drop and a 0.1598 lower uncertainty bound. Eleven images and an unsupported class both correctly returned insufficient evidence. An isolated audit-path run with statistical alarms disabled also confirmed the known drop at frame 40, resolved it at frame 76, and produced no performance episode in the stable control. The tests confirmed the four-frame visibility delay and that future label changes leave earlier outputs intact. These checks did not run River or the API regression suite.
- The archived genuine reference detections gave 48 TP/148 FN for needle marks, 3/19 for holes, 2/21 for missing yarn and 1/14 for stains. Each class was eligible for comparison. In both archived 24-frame live sessions, 20 labels had appeared at the closing frame. The first complete 12-image audit block in each had 30 comparable defects, recall 0.0333, expected recall 0.1919 and a 0.0928 lower uncertainty bound. This is one block of evidence in each session. Neither has enough released images for a second block, and the same adverse evidence in the stable control prevents attributing it to the brightness intervention.
- The frozen development data support the paired 36-frame, 56-frame and two leave-group-out plans. All figures from the revised detector suite and the new calibration choice remain pending until the Docker run. Python compilation, JSX parsing, Compose configuration and Git whitespace checks are local preflight checks only.

## Owner verification

Use regular PowerShell from the workspace with Docker Desktop running. No new migration is required beyond the installed P4 schema. Wait for the reassessment to finish before starting a fresh drift analysis session, so that it pins the evidence-selected settings.

```powershell
docker compose build api worker frontend
docker compose run --rm --no-deps worker python -m texdrift.drift_reassessment
docker compose up -d --no-deps --wait --wait-timeout 120 api worker frontend
docker compose exec -T api python -m pip check
docker compose exec -T api ruff check .
docker compose exec -T api python -m pytest -q
docker compose exec -T frontend npm run build
Get-FileHash data/p2/drift-calibration.json,data/p2/drift-experiment.json
$api = 'http://localhost:8000/api/v1'
Invoke-RestMethod "$api/drift/comparison" | Select-Object calibration,baseline_summary,summary | ConvertTo-Json -Depth 12
```

If the revision output directory already has results, keep them. A separate diagnostic execution can use `--output /models/<new-folder>`, although the dashboard reads the default revised directory. The raw bounded numerical experiment can also run independently with `python -m texdrift.drift_reassessment --numerical-only` inside the worker.

At `http://localhost:5174`, create a new development Replay with the existing fitted reference, then switch to Monitoring. Confirm the revision and calibration ID are shown. Compare contrast, brightness and embedding distance, inspect a raw flag's confirmation stage, and check that the audit displays incomplete support until a full eligible block has been evaluated. The automated parity test covers the exact same full events entering via the database adapter and the experiment runner, including pause, reconstruction and the delayed-label frontier.

## Acceptance gate

Record paired and longer scenarios by algorithm and selected policy, including false confirmations, misses, raw flags, other categories, delay, audit support, first rejection stages and analyzer overhead. Note any discrepancies when reproducing the initial paired traces. Verify the tests, builds and live dashboard before recommending closure. No changes to the active YOLO deployment, frozen partitions or P8 data are needed.

