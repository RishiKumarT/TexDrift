# P6.1 adaptation eligibility and preparation

## Status

**Engineering verification: PASS. Operational training eligibility: FAIL. Exploratory training: feasible with a distinct authorization path and a packaging fix.** The frame-88 pair satisfied the representative evidence gate. The later LabelAudit episode resolved and P5 retained the incumbent. No decision authorizes training. **Engineering verification: PASS.** The preparation code, migration, API, dashboard, package validator and Colab notebook are implemented. No operational package exists because there is no approved training recommendation. No package was uploaded, no model was trained or deployed, and no training resources were charged. The separately authorized initial acquisition used 20 label grants.

The live P5 ledger reported 100 label grants, 30 CPU minutes and zero T4 minutes available, with zero use or reservations. The active deployment remains YOLO11n v1, generation 1, run `ca728292-0319-47b4-857c-71697a781f70`. Its verified best checkpoint SHA-256 is `c04bb66293937ad5bf496d8b7104e554699cdb460dcaa89409a84805872e1434`. Registered v2 remains inactive and its original refinement rejection still stands. Monitoring remains `p4-operational-v1`.

## Genuine evidence

The P4 archive uses deterministic replay IDs. Its four LabelAudit cases were evaluated offline in P5 and have no PostgreSQL decision ID. The table uses the latest valid adverse block at each P5 endpoint, not a future block supplied to an earlier decision. All are independent operational LabelAudit confirmations for v1 generation 1. The affected supported class was needle mark in each case. Uncertainty is the P4 approximate lower bound for the measured recall loss.

| Archived session | Episode / P5 frontier | Released audits / groups / adverse blocks | Class-adjusted reference → observed recall | Loss / lower bound | Affected-class opportunities |
|---|---:|---:|---:|---:|---:|
| stable-17 | 28 / 36 | 32 / 5 / 2 | 21.16% → 8.57% | 12.59 / 4.84 pp | 52 |
| contrast-17 | 28 / 36 | 32 / 5 / 2 | 21.16% → 5.71% | 15.45 / 8.38 pp | 52 |
| class_mix-71 | 40 / 56 | 52 / 4 / 3 | 22.29% → 8.33% | 13.96 / 7.17 pp | 90 |
| fabric_appearance-71 | 52 / 56 | 52 / 5 / 2 | 23.92% → 8.77% | 15.15 / 8.48 pp | 75 |

Each failed the 10-group audit gate. The two short cases also failed the 50-image gate. Each had zero eligible adaptation examples and no GPU capacity. A supported deficit under stable replay illustrates why below-reference recall is not proof of drift causation. The class-mix row at its original confirmation used 22.15% reference recall, 11.63% observed recall and a 2.84 pp lower bound. Additional released labels at the endpoint explain the difference. A single future grant cannot change any of these decisions.

The genuine live P5 decision list contained one confirmed Page-Hinkley visual episode and two retentions. Visual session `662e82e2-a9dc-41f8-962c-41c4027874cd`, decision `3b4235d4-7688-4121-8584-80df47a1661d`, had 20 released audit images across six groups and no independent performance confirmation. It recommended collecting labels. The other inspected persisted decision IDs were `179d299a-90b2-4f3a-84c3-c1f4108f4c9d` and `e699f8d1-4fef-427a-ad19-cc6885c4d371`. Neither can justify training.

## Adaptation inventory and conditional label plan

The verified P1 aggregate counts below describe the entire partition. They were used to assess feasibility, never to choose individual unreleased samples.

| Inventory | Images or boxes | Positive groups |
|---|---:|---:|
| Adaptation images | 247 | 15 total groups |
| Defect-free images | 49 | Not measured here |
| Needle-mark boxes | 336 | 4 |
| Hole boxes | 51 | 3 |
| Missing-yarn boxes | 67 | 5 |
| Stain boxes | 127 | 6 |

The proposed plan lists all 100 exact sample IDs in [label-release-plan.json](../data/p6_1/label-release-plan.json). SHA-256 `a3e06239342769f6afb9c0bcbdb0eacd77087f4cce70c07c4ff871538dbb4034` applies to the generated file. Rank groups and sample IDs by seeded SHA-256 (seed 6101), then take one image per group per round until the quota. The first 20 cover all 15 inferred groups. Five batches of 20 would use 100 label grants and no GPU reservation by themselves. The selector uses IDs, groups and source checksums only. It does not read individual box content to rank candidates or guarantee affected-class or negative support in the resulting subset. Measure that support from the real ledger after an authorized release. Full retraining needs 20 adaptation groups under P5 and the whole frozen partition has only 15.

The frame-88 pair met representative support. The owner authorized staged label acquisition and a 15-minute T4 cap. Three batches were released under valid collection recommendations. The follow-up stopped at RETAIN_MODEL and no more labels will be sought. Training execution remains unauthorized. At 100 eligible adaptation images, P5 estimates **2.15 T4 minutes plus a 1.13 CPU-minute validation proxy** for 20 epochs on 200 total images. Neither estimate is measured P6 consumption or a guarantee of capacity. Release commits use the actual operator grant timestamp, count as simulated labeling, and can only influence a later eligible frontier. Do not release extra labels solely to reach a desired result.

## One predeclared diagnostic replay pair

[Ordered replay manifests](../data/p6_1/development-replay-plan.json) contain exactly two traces, identical in order. File SHA-256 is `6c43f9223c21bcc6af1ecf92259914f3e2e9c0cf94f8c8937b88f1752e40f3ea`. Both use the full 100-image non-reference development slice, seed 6102, 1.5 FPS and the existing three-frame label delay. The treatment uses brightness factor 0.55 from sequence 25, with labels unchanged. A group-balanced order preserves every group in the post-onset portion visible at the final frontier. At most 96 source labels reach P4's processed-time frontier, with 72 post-onset images across ten groups at that point. One paired diagnostic will reuse 71 source images seen in the previous P4 short/long assessments. There are 29 unevaluated-by-those-traces images and no independent new capture groups. The two arms share images; they are not independent replicates.

### Structural preflight and stop decision

The frozen file hash matched. Both arms contain the same 100 unique source images across 10 inferred groups. Stable frames are unchanged. The shifted arm applies Pillow brightness factor 0.55 from frame 25. Annotation geometry remains unchanged. The configured delay is three frames. The following observation exposes each release to P4 because the worker records each frame timestamp before recording that frame's releases. At the fixed frame-100 frontier, P4 can see source frames 1–96, forming eight 12-image blocks.

| Source block | Complete at replay frame | Distinct groups | Comparable boxes |
|---|---:|---:|---:|
| 1–12 | 16 | 7 | 29 |
| 13–24 | 28 | 5 | 23 |
| 25–36 | 40 | 10 | 23 |
| 37–48 | 52 | 4 | 26 |
| 49–60 | 64 | 4 | 30 |
| 61–72 | 76 | 4 | 40 |
| 73–84 | 88 | 4 | 23 |
| 85–96 | 100 | 1 | 17 |

P5 counts distinct groups over all visible audit releases. It does not require the two consecutive adverse P4 audit blocks to contain ten groups. The frame-100 census can reach 96 images and ten groups, including 72 post-onset images across ten groups. Adjacent pairs contain respectively 7, 10, 10, 4, 4, 4 and 4 groups. P4 needs two consecutive supported adverse blocks to open a LabelAudit episode. P5 also needs the latest completed block at the decision frontier to support a recall loss. All four reference classes meet the reference-support rule, so the 17 ground-truth boxes in the last block are its exact comparable box count for either arm. The P4 minimum is 20. Even zero recall in both arms would leave frame 100 unsupported. Earlier adverse blocks cannot replace the latest completed block.

The pair was **not run** because the predeclared primary frontier cannot establish genuine training eligibility. No replay recall, deterioration, uncertainty bound, episode count or recommendation was measured. These are structural data counts and cannot establish deterioration or its absence. The previous P4/P5 performance evidence remains unchanged. The plan reuses 71 images and five groups from the prior P4 short/long assessments. The other 29 images and five groups were outside those assessments, and the study draws both traces from the same existing FabriD development pool.

The earlier live stable and brightness runs sustained 1.415 and 1.353 FPS at a configured 1.5 FPS. Their per-frame processing P95 values were 347 and 309 ms. Using their observed FPS gives roughly 71–74 seconds per 100-frame arm, or about 2.4 minutes sequentially before detector refresh and decision persistence.

### Owner-approved frame-88 amendment

Before either arm ran, the owner approved [the exact first 88 entries of each arm](../data/p6_1/development-replay-frame88.json) as protocol `p6_1-frame88-pair-v1`. SHA-256 is `a960c33c881f0da6592665dac56158eea6a2bebd5e55b1d867e188cbaaeebe8e`. The original frame-100 file remains unchanged and was never executed. The revised file pins v1 generation 1 and its checkpoint digest, the matching development manifest and P4 policy, and a single decision frontier at 88. Both arms contain 88 distinct source images across ten groups. Each uses the same order and labels. The shifted arm uses factor 0.55 starting at frame 25. Fifty-nine sources from five groups appeared in the earlier assessments; there are 29 other sources from the existing FabriD development pool. Repeated images and groups do not establish independent final evidence.

At 88 the scheduled visibility is 84 distinct audits across ten groups, including 60 post-onset source images across ten groups. The final two audit blocks contain 40 and 23 comparable boxes. Those blocks alone span four groups. P5 counts group coverage across all 84 visible audit releases, while P4 requires adverse support in consecutive complete audit blocks. The fixed frontier clears those structural prerequisites. Actual box matches, recall, lower bounds and episode decisions still require execution. The earlier measured replay throughput of 1.353–1.415 FPS implies roughly 62–65 seconds per 88-frame arm before analysis.

The one-shot runner registers deterministic session IDs and checks for prior registration before starting. It uses the existing persisted CPU replay, P4 API analyzer and P5 API evaluator and verifies that each eligible release is visible at the as-of frontier. A completed arm is preserved even if the second arm fails. A runner error does not authorize a repeat.

```powershell
docker compose cp data/p6_1/development-replay-frame88.json worker:/tmp/texdrift-frame88.json
Get-Content scripts/run_p6_frame88_pair.py -Raw -Encoding UTF8 | docker compose exec -T worker python -
```

The owner ran the two arms once. The resulting complete episode, release and decision evidence is preserved in `data/p2/p6-frame88-results.json`. SHA-256 `af4c1e3e71c1225da6db9be2374beadefa9e4e9f43f179f7dffd0363d9e03269` and protocol SHA-256 `a960c33c881f0da6592665dac56158eea6a2bebd5e55b1d867e188cbaaeebe8e` were verified. The commands above are the recorded execution procedure. Do not rerun the pair.


## Measured frame-88 outcome

Both arms verified v1 generation 1, run `ca728292-0319-47b4-857c-71697a781f70`, with the checkpoint hash recorded above. Both used `p4-operational-v1` and P5 v1.0. Each exposed 84 distinct released audit images from ten groups, with affected classes needle mark and stain, 88 affected-class opportunities and four adverse blocks (frames 16, 28, 76 and 88). Both passed representative support and confirmed independent LabelAudit performance episodes at frame 88. Both recommended COLLECT_LABELS for 20 images, with zero authorized adaptation images. The saved decisions matched the live records, and neither has an approval or job.

| Arm | Session ID | Decision ID | Measured replay time |
|---|---|---|---:|
| Stable | `8cc98952-a490-5645-ae66-4f108c8413a3` | `b86a7b92-0eb2-4c90-a4c3-5047e0af2ebe` | 71.97 s |
| Brightness | `352c36bd-d6ac-58aa-aa87-926c7cf63183` | `f6ff16c8-bbd9-4039-8fb1-d58909cc1da0` | 58.68 s |

| Confirming audit blocks, both arms | Comparable boxes | Observed recall | Adjusted reference recall | Loss | Lower uncertainty bound |
|---|---:|---:|---:|---:|---:|
| Audit at 76 | 40 | 2.50% | 19.72% | 17.22 pp | 11.93 pp |
| Audit at 88 | 23 | 4.35% | 17.19% | 12.84 pp | 4.85 pp |

Both arms had an earlier resolved LabelAudit episode at frame 28. The shifted arm also had operational Page-Hinkley visual and prediction episodes at 40. Visual brightness confirmation was 15 frames (10 logical seconds) after onset at 25. The prediction episode resolved. Its ADWIN visual episode at 64 was a comparator observation. The stable arm had no Page-Hinkley confirmation. Across 60 paired post-onset audited images and 142 comparable defects, stable recall was 12/142 (8.45%) and shifted recall 14/142 (9.86%). The transformed arm had 1.41 percentage points higher observed recall. Both had the same below-reference deterioration in the two confirming blocks. The proposal is **performance-driven adaptation**. The pair demonstrates brightness sensitivity in the monitor, without establishing brightness-induced performance deterioration or a general benefit from brightness augmentation.

## Final acquisition and decision gates

The exact proposal is [label-release-plan.json](../data/p6_1/label-release-plan.json) with the SHA-256 above. Its 100 distinct IDs, source hashes and order were reproduced solely from sample ID and capture-group metadata, using source hashes for provenance. It covers 15 inferred groups, even in the first batch. The full adaptation inventory has 336 needle-mark and 127 stain boxes. The selected subset's affected-class box support is deliberately unknown. Only post-grant ledger totals may demonstrate at least 20 needle-mark and 20 stain boxes. With zero prior grants, five accepted batches of 20 exhaust the 100-grant budget. If the released pool misses either class floor, stop and report the shortfall. Do not swap images using unreleased annotations. Full retraining is structurally unavailable because P5 requires 20 adaptation groups and the entire partition has 15.

The frame-88 decision authorizes a recommendation for up to 20 samples; it does not grant labels. After separate owner approval choose the stable decision as the single starting recommendation (the two arms share sources and neither justifies a duplicate acquisition). Submit batch 1 only. For each later batch require a distinct fresh chronological P5 decision that still recommends collection and has remaining capacity. Verify the timestamp and quota and record each decision ID and grant receipt. Stop if a fresh decision retains, blocks or loses representative support. The release endpoint checks membership and budget but does not bind a release to a recommendation. The operator must enforce that linkage and must never use one decision to submit all 100 or count both arms as independent authorizations.

The old replays are complete. A grant timestamp later than frame 88 can enter only a new permitted development observation frontier whose processing time follows the grant. Prefer new representative specimens. On this archive, any replay reuse must be disclosed and cannot count as independent confirmation. Before taking the first grant, predeclare one separate chronological development follow-up with fixed evaluation frontiers (for example 28, 40, 52, 64 and 88), sufficient group support and no rerun of the frame-88 pair. Pause and evaluate at each designated frontier; acquire another batch only if the new recommendation supports it. The final frontier must occur after the fifth grant for all 100 to be visible. A predeclared follow-up can stop without five recommendations. No alternative frontier may be selected based on outcomes. P5 keeps the original frame-88 decisions immutable and rechecks fresh released support, active model and resource eligibility before any separate training recommendation or approval. Availability of an appropriate follow-up and class support are remaining prerequisites.

A proposed 15-minute T4 cap covers the unchanged 2.15-minute P5 estimate and the illustrative 2.59–8.62-minute startup/validation sensitivity cases below. It is not a measured upper bound. Keep the 30-minute CPU cap. The internal inference proxy is 1.13 minutes. Evaluating both models on both promotion slices entails 1,460 image-model passes, about 4.34 minutes of inference at the same benchmark P95 plus load, image transforms and scoring. Neither estimate is expenditure. The venue cap authorizes capacity only; reservation requires a new eligible and separately approved recommendation.

The exact proposed fine-tune uses v1 checkpoint `c04bb66293937ad5bf496d8b7104e554699cdb460dcaa89409a84805872e1434`, 100 released adaptation and 100 historical rehearsal images, the frozen 374-image train_val set, 20 epochs, batch 8, 640px, seed 42, fresh AdamW, learning rate 0.0003, AMP, deterministic execution, workers zero, no mosaic, close-mosaic zero, scale 0.15 and translate 0.05, with remaining defaults from pinned Ultralytics 8.3.161. Rehearsal covers historical categories and negatives before seeded group round-robin fill. Do not add targeted 0.55 brightness augmentation: this pair provides no basis to prescribe it.

## Preparation and validation

The preparation endpoint accepts only an approved P5 fine-tune or full-retrain decision against the active deployment and unchanged resource/configuration digest. It re-reads the as-of adaptation ledger, verifies every pinned sample, checks the reservation and parent checkpoint, and rejects unsupported actions. Job and download metadata pin recommendation, policy, frontier, parent generation and MLflow lineage, package hash, sample manifest, original manifest hashes, estimation and training configuration. PostgreSQL stores at most one job per approval. Retry with identical inputs reuses the job and package; a failed preparation can retry under the identical contract. Approval remains a reservation. Completion describes training/validation lineage and must never implicitly activate a model. Later states for external execution, import, validation, rejection and completion exist as transition guards. P6.1 exposes preparation and download only. P6.2 can use the P2 result names, allocation receipts and MLflow registration flow after verifying P6-specific lineage.

Fine-tuning uses the incumbent with a fresh optimizer, every approved adaptation image and the pinned 1:1 historical rehearsal count. Rehearsal first covers the four classes and a defect-free example from original train, then fills from seeded group round-robin order. Full retraining uses eligible adaptation plus all original train, with verified generic YOLO11n initialization. The source allowlist excludes development, promotion and final data. Exact image hashes, decoded-image hashes, source IDs and capture groups guard leakage. The entire original train_val split selects best.pt. It remains group-disjoint from training. The job records image, group, negative and per-class box counts and internal manifest/checkpoint hashes.

[Proposed independent protocol](../backend/texdrift/p6_validation_protocol.json) is pinned by hash and requires owner approval before training. For a brightness-targeted candidate, evaluate original and factor-0.55 paired variants of the same frozen promotion images, with matched geometry and fixed CPU conditions for both models. No promotion labels were opened in P6.1. The existing lifecycle gains/guardrails apply: target mAP@50:95 gain ≥0.02, clean mAP@50:95 loss ≤0.02, and supported clean class recall loss ≤0.05. A guarded class needs at least 20 positive boxes across five groups. Report paired group-bootstrap uncertainty, both APs, overall and per-class precision/recall, and measured training and validation resource use. Proposed additional limits are clean defect-free false-positive image-rate increase ≤5 pp with at least 30 negatives, and paired CPU p95 within 500 ms and 1.2× incumbent. The absolute target comes from the existing CPU replay budget; the relative and negative guards are proposed checks against material operational regression. Confirm them before training or freeze an owner-approved alternative. The proposed file SHA-256 is `943574e3340b3830c8bf2072d2beccf68c911c0c617e3315d3962e305c0b9a93`. Report affected-class needle-mark and stain AP@50, AP@50:95, precision and recall on each slice in addition to aggregate metrics. The protocol has a class-level clean recall guard and does not require an additional target-class AP gain. Score AP at confidence 0.001; use 0.25 confidence, 0.70 NMS IoU and 0.50 matching IoU at the operating point. Time 24 identically sampled images after three warmups with two CPU threads, batch 1 and 640px. The shifted promotion slice is a predefined stress test, not a causal claim about the measured performance problem. Missing support blocks an acceptance claim. Record any failed candidate as rejected, without reselecting thresholds.

## Training workload review

The conditional workload is 100 approved adaptation images and 100 seeded original-training rehearsal images, with 374 frozen train-validation images for checkpoint selection. It uses 20 epochs, batch eight, 640px, seed 42, a fresh AdamW optimizer, learning rate 0.0003 and the active v1 checkpoint. At 25 training batches per epoch the plan provides about 500 updates, subject to the pinned framework's loader behavior. This is a meaningful small transfer-learning pilot. The 1:1 rehearsal allocation helps preserve older classes. Only 100 images are newly granted, class balance is not guaranteed, and original-condition adaptation examples may not address a simulated brightness shift. Recovery or promotion can only be established independently.

The 885.19 s P2 T4 refinement anchor used 1,373 training images, 20 epochs at 640px and batch eight. Scaling its image-epoch workload gives `885.19 × (200 × 20)/(1,373 × 20)/60 = 2.149` T4 minutes, rounded up to 2.15. The CPU inference proxy uses the P2 24-image benchmark, a 0.703 s load and 178.26 ms P95 at 640px. `(0.703 + 374 × 0.17826)/60 = 1.123` CPU minutes, rounded up to 1.13. The 30-epoch 1,517.50 s baseline T4 anchor applies to full retraining. The 43.35 s, 320px CPU smoke run does not justify a 640px CPU training estimate. Linear scaling can understate startup and the fixed 374-image per-epoch validation work. The CPU proxy excludes metric computation and independent promotion evaluation. These are separate planning estimates, not observed expenditures or reliable upper bounds. The refinement CSV records a 47.06 s first epoch, median 42.34 s for later epoch intervals and 857.63 s at the last epoch. Recorded fit duration was 885.19 s, leaving 27.56 s after that CSV timestamp. First-epoch premium is about 4.72 s relative to the median. Neither the premium nor the tail is a causal measurement of startup alone. Per-epoch T4 validation was not timed separately.

A fixed-overhead sensitivity check keeps the observed first-epoch premium and tail, scales only the variable share of the median epoch, and retains its assumed fixed validation/overhead share. At fixed shares of 0%, 25% and 50%, this gives 2.59, 5.61 and 8.62 T4 minutes respectively. The shares are assumptions and the span is not a confidence interval. The existing 2.15-minute P5 policy estimate is unchanged. The 1.13 CPU-minute inference proxy remains separate from the T4 estimate and omits scores and promotion overhead. Actual P6 expenditure remains zero.

## Verification and commands

The owner verified all four Docker image builds, healthy API/worker/frontend containers, Alembic `0006_adaptation_jobs (head)`, pip check, Ruff, **41 backend tests in 10.31 seconds**, and the frontend production build in **2.43 seconds**. The 109 existing deprecation warnings remain nonblocking.

The live API returned HTTP 200 with null job details for all three existing decisions, HTTP 409 for preparation without approval, and HTTP 404 for downloading an unknown job. The decision list contains two retentions and one collect-label recommendation, with no approvals. Budget use and reservations are zero. The live model is v1 at generation 1, v2 is registered and inactive, and monitoring reports `p4-operational-v1`. The owner verified the migration head. No real package creation was exercised.

For future reproduction:

```powershell
docker compose build migrate api worker frontend
docker compose run --rm --no-deps migrate
docker compose up -d --no-deps --wait --wait-timeout 120 api worker frontend
docker compose exec -T api alembic current
docker compose exec -T api python -m pip check
docker compose exec -T api ruff check .
docker compose exec -T api python -m pytest -q tests/test_adaptation_jobs.py
docker compose exec -T api python -m pytest -q
docker compose exec -T frontend npm run build
$api = 'http://localhost:8000/api/v1'
Invoke-RestMethod "$api/models" | Select-Object active_id,generation
Invoke-RestMethod "$api/drift/policy" | Select-Object id,policy
Invoke-RestMethod "$api/adaptation/budgets"
Invoke-RestMethod "$api/adaptation/decisions/3b4235d4-7688-4121-8584-80df47a1661d/job"
# Expected: HTTP 409 because this decision has no approved training reservation.
Invoke-RestMethod -Method Post "$api/adaptation/decisions/3b4235d4-7688-4121-8584-80df47a1661d/prepare"
```

The Alembic head should be `0006_adaptation_jobs`. In the Adaptation workspace an existing collect or retain decision should show its blockers and no preparation button. The synthetic API test exercises preparation and idempotent download in an isolated database. Do not grant labels or approve a real job merely to smoke-test P6.1. When separately authorized, upload the prepared ZIP to [the P6 Colab notebook](../scripts/TexDrift_P6_Colab.ipynb), verify its external SHA-256, and retain the downloaded result ZIP and checksum for P6.2. The notebook has not been executed.


## Revised promotion contract and actual acquisition

The owner changed the independent primary objective before any candidate training or evaluation. The stable and brightness-shift arms showed identical confirmation-block deficiencies; the shifted arm did not show extra deterioration across the paired post-onset audits. The [new frozen protocol](../backend/texdrift/p6_validation_protocol.json) requires **clean macro mAP@50:95 gain of at least 0.02 across needle marks and stains**. Shifted brightness is a secondary paired robustness assessment. Overall clean mAP@50:95 loss remains at most 0.02, supported clean per-class recall loss at most five points, and clean negative false-positive image-rate increase at most five points. CPU P95 must be within both 500 ms and 1.2 times the incumbent. The original support floors, all overall/per-class reporting, paired group uncertainty and actual resource accounting remain. No promotion labels or candidate results were inspected. Revised SHA-256 is `dc681ec53ccf407b80a913dd6e04522314cdf9a31cf80e78fbb8a854b47574b8`. The byte-for-byte [original proposal](../backend/texdrift/p6_validation_protocol_brightness_proposal.json) retains SHA-256 `943574e3340b3830c8bf2072d2beccf68c911c0c617e3315d3962e305c0b9a93`.

Before any grant, the [separate acquisition protocol](../data/p6_1/acquisition-followup.json) was frozen with SHA-256 `48a5f68845093334267f84962a8d13d469354c6649242d5ab0f13a74c34b5490`. It is a single stable replay with all 88 previously observed source images from ten inferred groups. A seed-6105 hash order within each 12-source audit block preserves block composition and provides a distinct chronological sequence. This operational follow-up adds new as-of timestamps, not independent development specimens. It uses the unmodified P4 release delay and fixed decision frontiers 28, 40, 52, 64 and 88, which can expose 24, 36, 48, 60 and 84 audits. The initial stable frame-88 decision is used exactly once for batch 1. Frontiers 28, 40, 52 and 64 can authorize batches 2–5 respectively, only if each returns a distinct eligible 20-label COLLECT_LABELS recommendation. Frame 88 is the final evaluation if the run has not stopped. Grants occur while replay is paused at its declared frontier, with ledger timestamps strictly later than that decision's cutoff. Only subsequent observations can see the grant. Stop at a different action or exhausted budget. P5 retains its cooldown and duplicate-episode checks for weight-changing actions; the runner separately prevents repeated collection authorizations and repeated batches.

The supported local Compose configuration is staged for 15 T4 minutes, 30 CPU minutes and 100 label grants. Policy stays `p5-conservative` v1.0; full configuration digest is `e7a6475eaa4743a97d93c468e0ed48b2cff69aeb9eb4aa23b7c3df1593c55875`. The running API still needs restart with that configuration. No evidence, cooldown or eligibility thresholds changed.

The live release endpoint acknowledged **20 newly persisted grants** for batch 1 under decision `b86a7b92-0eb2-4c90-a4c3-5047e0af2ebe`. The [receipt](../data/p6_1/acquisition-batch1-receipt.json) records the client request/response window 11:31:10.484–11:31:12.998 UTC. Joining those confirmed IDs against the verified adaptation manifest yields 20 images, 15 inferred groups, six negatives, and needle mark / hole / missing yarn / stain counts **26 / 3 / 2 / 10**. The database release timestamp will be read directly by the follow-up runner; the client window is not a substitute. The immediate live budget read showed 20 labels used, 80 remaining, zero CPU/GPU use, and zero reservations. Fine-tuning does not yet qualify: the roster has only 20 of the required 100 images, and stains have 10 of the required 20 boxes. Fresh representative evidence and P5's final decision must come from the legitimate later frontier.

Docker engine access remains denied in this session. The owner-side continuation, using the same workspace, is:

```powershell
docker compose build api worker
docker compose up -d --no-deps --wait --wait-timeout 120 api worker
docker compose cp data/p6_1/acquisition-followup.json worker:/tmp/texdrift-acquisition-followup.json
docker compose cp data/p6_1/label-release-plan.json worker:/tmp/texdrift-acquisition-labels.json
Get-Content scripts/run_p6_acquisition_followup.py -Raw -Encoding UTF8 | docker compose exec -T worker python -
```

The runner requires the approved live policy digest, 20 existing grants and no reservation. It records exact ledger timestamps, each decision and any later grants in `data/p2/p6-acquisition-followup-results.json`. It refuses to register the follow-up twice. It can stop with fewer than 100 grants. No approval, reservation, package preparation, training or deployment is available through this runner.


## Acquisition completed and operational outcome

The owner ran the frozen follow-up once. The [complete report](../data/p2/p6-acquisition-followup-results.json) has SHA-256 `2697d505cc3ad0fb4c9e4c299ce04e71f2d265920dce555491fedafc43db6153` and protocol SHA-256 `48a5f68845093334267f84962a8d13d469354c6649242d5ab0f13a74c34b5490`. Session `fa99551f-ac89-5623-aa6e-33e2bc25910c` used active YOLO11n v1 at generation 1.

| Frontier | P5 decision | Decision ID | Acquisition outcome |
|---|---|---|---|
| 28 | COLLECT_LABELS | `a6f1220f-4a16-4ae9-bbcc-0d17eef6a737` | Batch 2 granted. |
| 40 | COLLECT_LABELS | `3c860aec-2b6d-45d4-bae3-20d4c2a80b23` | Batch 3 granted. |
| 52 | RETAIN_MODEL | `55075f8d-9f62-4048-89e4-e7a8db6eceb9` | Stopped. Batches 4 and 5 remained unreleased. |

The independently operational LabelAudit episode confirmed at frame 28 and resolved at frame 52. The final decision has no eligible fine-tune: representative adverse evidence was unavailable, the ledger had 60 of 100 required images, and stain support was 19 of 20 required boxes. The 60 released images covered 15 inferred groups, with 78 needle-mark, 13 hole, 8 missing-yarn and 19 stain boxes. The remaining label budget is 40. GPU and CPU use and reservations are zero under the 15/30-minute caps. The ledger timestamps for batches 1–3 were respectively 2026-12-21 11:31:13.141265 UTC, 11:47:20.755397 UTC, and 11:47:30.809794 UTC. All preceded the final decision cutoff of 11:47:38.659920 UTC. Original decisions, evidence and threshold settings remain unchanged. No further replay search or label acquisition is planned.

## Operator-initiated exploratory experiment assessment

The 60-image release ledger can support a small separate experiment. The frame-52 RETAIN_MODEL decision is context only. It remains unmodified and grants no training authority. The exploratory job would not count as a P5 intervention, a policy recovery outcome, or a successful strategy arm in P8.

A read-only dry run verified the parent checkpoint SHA-256, all 494 selected source image checksums, frozen manifest hashes and disjoint input IDs, decoded hashes and inferred groups:

| Input | Images | Groups | Defect-free images | Needle / hole / missing yarn / stain boxes |
|---|---:|---:|---:|---|
| Released adaptation | 60 | 15 | 15 | 78 / 13 / 8 / 19 |
| Deterministic seed-42 rehearsal | 60 | 60 | 8 | 52 / 4 / 26 / 22 |
| Internal train validation | 374 | 33 | 80 | 488 / 87 / 107 / 118 |

The canonical hashed sorted ID lists are `6978e5165f96fc227064c334a8343042ee922ab065d2096dad3e1136d674b073` for adaptation and `e3fa2a58c80d30a59f5e72aedd7897a4eab9f208e77244c1e9ee70e79d575152` for rehearsal. The inherited group-balanced rehearsal rule also keeps clean examples and all four classes. All 60 adaptation YOLO label sidecars are absent by design because P1 exports sidecars only for original train and train_val. The current package writer requires a sidecar for every row and would fail on this pool. Reuse the canonical label converter to generate labels inside the package only for grants already verified against the frozen adaptation manifest at the pinned cutoff, including explicit empty negative labels. Keep strict existing sidecar comparisons on original train and train_val. Do not expose or materialize labels for ungranted samples.

### Minimal implementation required after authorization

1. Reuse AdaptationJob and the existing transitions, download, split and ZIP code. Add a job origin and research authorization shape with explicit database constraints. A policy job must keep its non-null foreign key to an approved P5 decision. A research job must have no policy-approval link and must have its own immutable owner authorization, request/experiment ID and provenance. Store a read-only source decision reference, initiating actor, reason, exact 60 IDs, manifest and checkpoint digests, frame-52 cutoff, configuration and validation protocol hash. Use a unique request ID for idempotency. Extract the common preparer from the P5-only handler; keep its approval check intact.
2. Use separate research draft, approval and execution actions. A draft may hold a verified plan but neither reserve resources nor issue an executable package. Explicit owner execution approval for the pinned draft permits an atomic budget reservation and package export/claim. Recheck ledger timestamps and media, current deployment generation and checkpoint, current caps and provenance under the same deployment lock used by P5. Add research reservations and eventual actual receipts to shared capacity checks, while keeping them out of P5 history, escalation, and recommendations. Release a reservation against actual elapsed cost, including failed attempts. Store reservations, execution and validation as separate facts.
3. Label the API and dashboard as operator-initiated research with no P5 approval. Carry origin and research job ID in the ZIP and Colab run evidence. Reuse the external import, evaluate and MLflow logging components after verifying job and package lineage. Use a distinct research MLflow experiment and explicit origin/authorization tags. Track the failed validation too, but mark the candidate rejected and ineligible for deployment. Passing validation still does not activate it.
4. Use the unchanged independent clean-primary protocol SHA-256 `dc681ec53ccf407b80a913dd6e04522314cdf9a31cf80e78fbb8a854b47574b8`. Require +0.02 clean needle-mark/stain macro mAP@50:95 and all existing clean regression, negative false-positive, latency and support gates. Report both clean and paired shifted slices. Keep the evaluated research run and artifacts separate from P8 policy-vs-static comparisons. Verify the new origin, stale execution denial, release cutoff, source verification, reservation idempotency and rejection in focused tests before execution approval.

If API/UI work cannot fit the deadline, use a narrow local operator command for research authorization, preparation and import that writes the same distinct PostgreSQL research record and reservation and emits the same MLflow tags. Reuse the existing packager and independent validator. A free-standing Colab notebook without durable authorization or accounting is not sufficient.

### Workload, estimates and approvals

The exact 120-image run would initialize from active v1 checksum `c04bb66293937ad5bf496d8b7104e554699cdb460dcaa89409a84805872e1434`, train 20 epochs at batch eight and 640px (about 300 steps), use seed 42, fresh AdamW at 0.0003, deterministic execution, AMP, zero workers, mosaic/close-mosaic zero, scale 0.15 and translate 0.05. Use all 374 original train_val images for checkpoint selection. Do not add targeted brightness augmentation based on this evidence.

P2's 885.19-second T4 refinement at 1,373 training images and 20 epochs gives the planning estimate `885.19 × 120 / 1,373 / 60` = **1.29 T4 minutes** after upward rounding. Retaining observed startup/tail and assuming 0%, 25% or 50% of median epoch time is fixed gives **1.77, 4.99 or 8.21 T4 minutes**. Those cases are illustrative, not a measured range or upper bound. The **1.13 CPU-minute** internal inference proxy is separate. Independent paired promotion inference is roughly another 4.36 CPU minutes before transforms/scoring, based on 1,460 image-model passes and two loads. Startup, actual training, validation and waiting must be measured and recorded separately from reservations. The 15 T4 / 30 CPU caps are plausible but do not guarantee fit. No extra label grants are requested.

Next, the owner must approve implementation and synthetic verification of the distinct research path (or its local-command alternative) for the exact pinned roster and protocol above. Then the owner must explicitly approve the particular verified job contract, package lineage and reservation before external execution. No further release, compute reservation, training, deployment or P6.2 execution has been authorized here.

## Implemented operator research preparation

Owner authorization `p6-research-frame52-preparation-v1` permits preparation of the specified research roster. It authorizes **no reservation or execution**. The authorization record pins the historical frame-52 RETAIN_MODEL decision as context, the original cutoff `2026-12-21T11:47:38.659920+00:00`, and active YOLO11n v1 generation 1. The parent run is `ca728292-0319-47b4-857c-71697a781f70` and its checkpoint SHA-256 is `c04bb66293937ad5bf496d8b7104e554699cdb460dcaa89409a84805872e1434`. No P5 recommendation or approval record is created by the research path.

The `0007_research_jobs` migration keeps the policy job foreign-key approval requirement and adds a constrained `operator_research` job origin. Research jobs use distinct reservation and actual-resource receipt fields. Physical capacity checks sum the two origins and expose research separately when it contributes. P5 history and recommendation eligibility still use the P5 approvals. Future P8 comparison code should use policy-only accounting, with research separately reported. The research draft route cannot create a reservation or actual resource receipt. Download and notebook execution are held; the research state machine also requires a separately approved reservation bound to the exact contract and package before an execution transition. This phase intentionally exposes no execution authorization endpoint. The shared future MLflow registration helper routes verified research executions to `TexDrift exploratory adaptation` with research ID and P8 exclusion tags. No research MLflow run or candidate exists.

The packager compares the allowlist with the released ledger, verifies the frozen adaptation manifest and exact source rows, validates image SHA-256 and bounded box geometry, then generates labels only in the ZIP. It creates empty labels for defect-free adaptation images. Historical train and validation sidecars are still compared against their manifest. It rejects unexpected partitions, duplicate sources and capture-group leakage. The original manifests and images were not modified. The roster is 60 adaptation images, 60 original-train rehearsal images and 374 original train-validation images, with the previously agreed 20 epochs, batch 8, 640px, seed 42, fresh AdamW at 0.0003, mosaic disabled, scale 0.15, translate 0.05, deterministic execution, AMP and zero workers.

### Exact held preview

| Item | Verified local value |
|---|---|
| Job ID | `980de22c-b29a-5a15-9c86-462ae5fa67c6` |
| Contract SHA-256 | `17faa4c5ccf9073f4486128b5a49e945b416f684fc47c359a2e312e50a9a8a38` |
| Adaptation partition manifest SHA-256 | `ca739c6d566087d8520d85e825d3b4c7ed7c52b0b038b1caa481e1d332fdd596` |
| Exact adaptation roster ID-list SHA-256 | `6978e5165f96fc227064c334a8343042ee922ab065d2096dad3e1136d674b073` |
| Ledger provenance SHA-256 | `aa385bb994ba047dae0dcad3b90f8849cd702cf09f8fa10fb22037f53deea1ad` |
| Rehearsal ID-list SHA-256 | `e3fa2a58c80d30a59f5e72aedd7897a4eab9f208e77244c1e9ee70e79d575152` |
| Packaged sample manifest SHA-256 | `c18e133ccd90ff87b3ad78bf3b2a55704317b52407d8fff2ef491f95bf23758f` |
| Training ZIP SHA-256 | `643c025c7c49f8f7596d30a199eb8ec5335ffc4658e17ed0b44521ef91bedad5` |
| ZIP size | 49,658,376 bytes |
| Reserved / spent | None / zero |
| Proposed reservation | 10 T4 minutes, 6 CPU minutes, zero additional labels |
| Frozen independent validation SHA-256 | `dc681ec53ccf407b80a913dd6e04522314cdf9a31cf80e78fbb8a854b47574b8` |

The [exact local contract and IDs](../data/p6_1/research-preview/verification.json) and [held ZIP](../data/p6_1/research-preview/training.zip) are ignored local artifacts. The preview was derived from the live persisted frame-52 evidence and the verified files. It is not a PostgreSQL job or a confirmation that the new service has deployed. The clean needle-mark/stain macro mAP@50:95 gain of at least 0.02 remains primary and all original clean and support guardrails remain. No promotion annotations or scores were inspected.

Six direct package, annotation, lifecycle and MLflow checks passed. A local SQLite constraint check rejected a policy-origin job without a decision link. Every member hash in the real held ZIP matched its metadata, including all 60 generated adaptation annotations and its 15 empty adaptation labels. The real-input preview contains 120 training images (75 groups, 23 negatives) and 374 internal validation images (33 groups, 80 negatives). Python and Colab code compile and JSX parses. Docker permissions block the full container suite and migration in this session. The owner previously verified the 41-test P6.1 build before this research change.

### Owner runtime verification

```powershell
docker compose build migrate api worker frontend
docker compose run --rm --no-deps migrate
docker compose up -d --no-deps --wait --wait-timeout 120 api worker frontend
docker compose exec -T api alembic current
docker compose exec -T api python -m pip check
docker compose exec -T api ruff check .
docker compose exec -T api python -m pytest -q
docker compose exec -T frontend npm run build
$api = 'http://localhost:8000/api/v1'
$body = @{ authorization_id = 'p6-research-frame52-preparation-v1' } | ConvertTo-Json
$draft = Invoke-RestMethod -Method Post "$api/adaptation/research/prepare" -ContentType 'application/json' -Body $body
$again = Invoke-RestMethod -Method Post "$api/adaptation/research/prepare" -ContentType 'application/json' -Body $body
if ($draft.id -ne $again.id -or $draft.package.sha256 -ne $again.package.sha256) { throw 'Research draft differs on retry' }
if ($draft.origin -ne 'operator_research' -or $draft.contract.execution_authorized -or $draft.research_reservation) { throw 'Research authorization boundary differs' }
$draft | Select-Object id,decision_id,origin,state,package,research_reservation
Invoke-RestMethod "$api/adaptation/budgets"
Invoke-RestMethod "$api/adaptation/decisions/55075f8d-9f62-4048-89e4-e7a8db6eceb9" | Select-Object selected_action,approval
```

Migration head is expected to be `0007_research_jobs`. A prepared draft remains held and its download should return HTTP 409. The unchanged P5 decision should still return RETAIN_MODEL with no approval and capacity should show zero reservations and no compute expenditure. The dashboard should show operator research separately. For a later separately authorized execution, the [Colab notebook](../scripts/TexDrift_P6_Colab.ipynb) uses a T4 and direct ZIP upload with displayed SHA-256 verification. Its current research training cell refuses execution. Do not start training using the held preview.

### Owner closure of research preparation

The API rebuild and container health passed. The final backend suite passed all 46 tests with 109 existing nonblocking deprecation warnings. The owner approved research preparation and the specific P6.2 execution contract. Operational P5 fine-tuning remains ineligible. The [P6.2 execution record](P6_2_VERIFICATION.md) records the separate authorization, reservation and validation workflow.
