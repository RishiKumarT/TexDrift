# P8 comparative evaluation

## Frozen design

The executable protocol is [p8_protocol.json](../backend/texdrift/p8_protocol.json), SHA-256 `6ae305b879a3bcd788a7ca178a7cdaaa2db0211c1c031d7c4ed6d0b5419164d8`. It pins both manifests, the v1 checkpoint and deployment, P4 policy and reference, the as-of adaptation ledger, scenario parameters, decision frontiers, cost caps and frozen detection settings. A decision ledger is written before the scorer opens the separate final-scoring manifest. The command has no deployment, training or label-grant writes.

Three arms start with v1 at generation 1 and receive the same chronological 196-image sequence and four-class mapping. Stable, abrupt and gradual replays reuse the same seeded image order. Abrupt brightness is 0.55 from frame 65. Gradual brightness ramps to 0.55 over 32 frames from frame 65. These are paired simulated input shifts on real FabriD images. Reusing a source image across scenarios does not add independent evidence. A replay audit label enters evidence at sequence +3. No future label can influence earlier frontiers. Policy decisions use P5 and operational Page-Hinkley or independent LabelAudit. ADWIN remains a comparator. A visual episode matches a brightness scenario from onset through the last frame. Pre-onset and stable-control episodes count as false confirmations. Detector delays use the shared logical 1.5 FPS clock.

The three arms share 15 T4 minutes, 30 CPU minutes, 100 training-label grants and the same 60 already authorized images as of the pinned real ledger cutoff. Replay audit annotations are a different pool and never become training labels. New collect recommendations are counted separately from authorized grants. No new grants are made during P8. The frozen P5 weight-adaptation floor is 100 released adaptation images, so the existing 60-image inventory cannot support it. The full-retrain anchor was 1,517.5 measured T4 seconds at 1,373 images and exceeds the equivalent 900-second T4 cap even before incremental examples. The periodic comparator uses a clearly named fine-tuning schedule at frames 64 and 128. It evaluates the confirmed 60 adaptation + 60 rehearsal footprint with 374 internal validation images and the recorded 20-epoch T4/CPU lifecycle timings as workload evidence. T4 workload alone was 171.72 s, while the remaining logical replay spans are 88.0 s and 45.33 s. An additional 158.94 s was measured for independent CPU validation. Both scheduled attempts are blocked before execution. The v3 experiment is a time anchor only, separate from policy outcomes.

The reduced-capstone protocol estimates no recovery advantage under the observed data and timing constraints. A matching workload is blocked by a practical estimate, not by a proven absolute latency lower bound. A future test with an approved larger stream and independently eligible training data is needed to measure recovery. Both v2 and v3 are excluded as adaptation checkpoints.

Independent final scoring reports clean and factor-0.55 results on the 394-image final-scoring partition, separate from final replay, candidate selection, and all policy decisions. Precision and recall in CSV use confidence 0.25 and matching IoU 0.50. AP uses confidence 0.001 and IoU 0.50:0.95 with NMS IoU 0.70. JSON retains per-class AP, operating outcomes, checkpoints, planned episodes, decisions, operation counts and separate evaluation timing. Unchanged deployments permit shared verified predictions across arms. Zero adaptation expenditure is distinct from measured CPU evaluation wall time.

## Run and verify

```powershell
docker compose build worker
if ($LASTEXITCODE) { throw 'Worker build failed' }
docker compose run --rm --no-deps worker python -m texdrift.p8_experiment /models/p8-frozen-v1
if ($LASTEXITCODE) { throw 'P8 evaluator failed. Preserve the output folder and report the traceback.' }
Get-Content data/p2/p8-frozen-v1/comparison.csv
Get-FileHash data/p2/p8-frozen-v1/protocol.json,data/p2/p8-frozen-v1/decisions.json,data/p2/p8-frozen-v1/comparison.json
```

Outputs are `data/p2/p8-frozen-v1/` protocol and decision ledger, final comparison JSON, comparable CSV and PNG chart. The frozen destination must be unused before running. The owner completed the protected run. Preserve the existing output directory. The report below was verified from the saved files.

## Final findings

**All three strategies kept the validated v1 checkpoint for the complete experiment.** The common stream contained 196 distinct source images from 15 capture groups per scenario. Stable, abrupt, and gradual conditions reused the identical order. Each scenario exposed 193 delayed audit images, with the same availability across arms. Those are 193 distinct sources reused across three scenarios. The common pool contained 60 previously released adaptation images. P8 granted zero additional training labels.

| Strategy | Observed intervention outcomes | Measured adaptation compute |
| --- | --- | --- |
| Static retention | Kept v1 throughout. Zero interventions or candidates. | 0 T4 min, 0 CPU min |
| Periodic fine-tuning | Six scheduled attempts across three scenarios. All blocked before training at frames 64 and 128. Zero candidates. | 0 T4 min, 0 CPU min |
| Cost-aware adaptation | 14 collect recommendations and 7 retain decisions across 21 frontiers. Collect counts were 2 stable, 6 abrupt and 6 gradual. No new grants, weight recommendations, executions or candidates. | 0 T4 min, 0 CPU min |

The periodic gate compared the measured matching research workload of 330.65 s for T4 execution plus independent CPU validation with the remaining logical windows of 88.00 and 45.33 s. That is a feasibility estimate for a scheduled intervention. Full retraining was estimated at 26.40 T4 minutes against the common 15-minute cap. Both feasibility figures are separate from measured P8 adaptation spending, which was zero.

All arms share these measured final-scoring results on 394 held-out images from 28 groups per slice. Precision and recall are at the fixed 0.25 operating confidence and 0.50 matching IoU. AP uses ranked detections.

| Final-scoring slice | Precision | Recall | mAP@50 | mAP@50:95 | Negative images with false detections |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 0.3350 | 0.0868 | 0.1839 | 0.0830 | 3/86 |
| Simulated brightness 0.55 | 0.3641 | 0.0987 | 0.1901 | 0.0829 | 5/86 |

The shared evaluator computed 359 unique replay predictions in 85.276 s of replay wall time. Final scoring took 144.872 s. These are CPU evaluation wall times, separate from strategy adaptation consumption. Predictor P95 at the AP confidence was 216.44 ms original and 178.35 ms shifted.

| Frozen detector | Matches | Abrupt / gradual delay | Stable false confirmations |
| --- | ---: | --- | --- |
| ADWIN | 2/2 | 39 / 55 frames (26.00 / 36.67 s) | 0/324 stable frame entries |
| Page-Hinkley | 2/2 | 15 / 23 frames (10.00 / 15.33 s) | 1/324 stable frame entries (3.09 per 1,000) |

Page-Hinkley also produced 16 stable raw alarms and two other post-onset episodes. The two shifts were simulated brightness changes on a reused source sequence. These results show the speed and false-alarm trade-off for this bounded protocol.

The identical arm metrics reflect the same live-model choice throughout. P8 established recommendation and execution feasibility outcomes. Successful policy-driven training, performance recovery and live redeployment remain undemonstrated. The independently rejected [operator research candidate v3](P6_2_VERIFICATION.md) remains separate. The replay and scoring cohorts were protected from training, candidate selection and threshold tuning.

## Saved evidence integrity

The decision ledger matched its report checksum and all ledger fields matched the corresponding fields in the report. All six CSV rows matched the JSON metrics, and the PNG decoded at 1,500 × 600 pixels. Outputs remain local and ignored by Git.

| Artifact | SHA-256 |
| --- | --- |
| `protocol.json` | `6ae305b879a3bcd788a7ca178a7cdaaa2db0211c1c031d7c4ed6d0b5419164d8` |
| `decisions.json` | `95b677765d224765af3c53199aa9644e51319a96abee03ec6a9825220e5f1323` |
| `comparison.json` | `71653e58986c60ec7bd805a13ea849180c9d180185757c794d072bd4503d185b` |
| `comparison.csv` | `ee678aa4a21afcd56c7899318e5c486afd74f8892399f1f534ec5e5b2397f8ac` |
| `comparison.png` | `ba44c9892d35180b9814ded4264309fbc46a4a873fdaf3faf319eac72c88f355` |
