# P4 frozen operational policy

The owner officially approved P4 and the frozen guarded Page-Hinkley policy for short-stream visual and prediction monitoring. Responsive ADWIN remains a research comparator. Both run against the same ordered observations. `LabelAudit` remains operational independently, including when detector qualification is insufficient.

## Decision and evidence

The initial revised calibration ranked zero false confirmations first and chose ADWIN over Page-Hinkley despite zero detected shifts. The qualification rule now requires at least one confirmed development shift in the expected event category and on the expected signal, with an identically ordered, same-seed stable control that did not confirm that signal. Among qualifying detectors, prefer fewer stable or pre-onset false confirmations, more qualifying detections, then shorter median delay. If none qualify, return `policy: null` and `insufficient_evidence`.

The initial revised calibration and both assessment lengths are development evidence. They produced six qualifying Page-Hinkley brightness detections, at delays of 11 and 19 frames on the short traces and 19 on the longer traces. ADWIN qualified in zero cases. The calibration control's brightness episode prevents its paired brightness episodes from counting as qualifying evidence. The calibration contrast episode relied on brightness. The evidence supports short-stream brightness sensitivity. The short and longer traces reuse images from five assessment capture-proxy groups. The original paired plans used 62 distinct images from a 72-image pool. Different seeds and transformations do not create independent specimens. The study does not establish sensitivity to contrast, class mix or fabric appearance. No threshold search was repeated, and final replay and scoring cohorts remain reserved for P8.

The checked-in `backend/texdrift/drift_policy_p4.json` records the decision ID `p4-operational-v1`, the reference and manifest digests, selected settings, effect floors, decision-source checksums, qualifying evidence and hashes of the historical revised calibration and experiment. The engine checks its approved settings against the record. The original and revised reports retain their historical operational outcomes, including the revised calibration's original ADWIN selection. The API presents current policy separately. New sessions pin the compatible approved configuration at the first successful monitoring refresh. Existing snapshots retain their historical configuration. A mismatched reference reports insufficient evidence and remains eligible for an otherwise supported independent labelled audit.

| Frozen item | Configuration |
|---|---|
| River | 0.22.0 |
| Operational Page-Hinkley | guarded, threshold 2.4, delta 0.005, alpha 0.999, minimum 12 per-frame updates or 5 supported distribution blocks |
| Comparator ADWIN | responsive, delta 0.10, clock 1, minimum subwindow 5 and grace 10 per frame or 3 and 6 for distribution blocks |
| Raw effect floors | Embedding 0.02, brightness 0.06, contrast 0.05, presence 0.20, class distance and confidence distance 0.14 |
| Visual and prediction confirmation | Disjoint blocks of 8 frames for visual/presence and 12 for prediction distributions. Two supported same-direction effect blocks plus a compatible recent alarm. Two supported in-band blocks per affected signal to resolve. |
| Labelled performance | Two disjoint eligible 12-image released-label blocks. At least six comparable positive images, 20 comparable defects and 80% class coverage. Reference class needs 12 boxes. Class-adjusted recall loss must reach the smaller of 0.10 and half the expected recall, with a positive uncertainty lower bound. |

## P5 consumption

Consume an open episode with `operational=true`, then route on `category`. Performance comes from `algorithm=LabelAudit`, independently of statistical alarms. Use its event identifier, model version and generation, reference identity, lifecycle state, and `impact` fields for comparison support, class-adjusted expected recall, observed comparable recall and uncertainty. A drop against the reference provides evidence about measured performance. Attribution to the simulated change requires a separate paired analysis; the stable control also produced a `LabelAudit` episode. Scenario metadata and inaccessible future labels do not enter this contract.

## Verification status

The preceding revision passed the owner-run 27-test suite, including database/evaluator adapter parity and delayed-label checks. For this policy patch, local validation reproduced the six qualifying hits directly from the preserved development report, checked the zero-detection and paired-control selection cases, and verified all four experiment file hashes. Backend compilation, JSX parsing and Git whitespace checks passed. The owner verified the final runtime with all 29 automated tests passing, successful dependency and Ruff checks, and a successful frontend production build. The owner passed all five dashboard checks covering the new session's pinned guarded Page-Hinkley policy, ADWIN comparison, historical calibration display, delayed-label visibility, and independent LabelAudit support.

## Owner deployment and verification

Run in regular PowerShell from the repo root. The P4 schema is already installed. Historical results should remain on disk.

```powershell
docker compose build api worker frontend
docker compose up -d --no-deps --wait --wait-timeout 120 api worker frontend
docker compose exec -T api python -m pip check
docker compose exec -T api ruff check .
docker compose exec -T api python -m pytest -q
docker compose exec -T frontend npm run build

$api = 'http://localhost:8000/api/v1'
$policy = Invoke-RestMethod "$api/drift/policy"
$policy | Select-Object id,policy,status,settings,comparators,label_audit_operational
if ($policy.policy -ne 'PageHinkley' -or $policy.settings.PageHinkley -ne 'guarded' -or
    $policy.comparators -notcontains 'ADWIN' -or -not $policy.label_audit_operational) {
    throw 'Frozen policy verification failed'
}
$comparison = Invoke-RestMethod "$api/drift/comparison"
$comparison | Select-Object calibration,operational_policy
$reference = '2b0d2f14-fc48-48ae-aa01-088dd7f310cc'
$body = @{ scenario = 'brightness_abrupt'; count = 48; onset = 17; fps = 1.5; label_delay = 3; seed = 42 } | ConvertTo-Json
$session = Invoke-RestMethod -Method Post -Uri "$api/replay/sessions?reference_id=$reference" -ContentType 'application/json' -Body $body
$report = Invoke-RestMethod -Method Post "$api/drift/sessions/$($session.id)/refresh"
$report | Select-Object session_id,policy_id,policy,policy_status,settings
if ($report.policy_id -ne $policy.id -or $report.policy -ne 'PageHinkley') {
    throw 'New session did not pin the approved policy'
}
Invoke-RestMethod -Method Post "$api/replay/sessions/$($session.id)/start"
```

In Monitoring at `http://localhost:5174`, select the new replay. Check that guarded Page-Hinkley is operational, ADWIN remains visible, and the historical calibration is labeled separately. Verify that pending labels stay unavailable until their release frontier and that the independent audit panel reports its support. This replay is a dashboard verification and does not need to generate a labelled episode. The adapter parity test supplies a controlled episode and asserts confirmation, model attribution, resolution and idempotent refresh.

GitHub Actions installs `backend/requirements.txt` before running the backend dependency check, Ruff, migrations and pytest. River and NumPy are already directly pinned there. The policy uses the Python standard library and the shipped freeze record. CI needs no dataset or model artifacts for these tests.

