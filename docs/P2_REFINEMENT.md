# P2 refinement protocol

This protocol was defined before inspecting any refinement results. Baseline version 1 stays active while the candidate is trained and compared.

## Run on Colab

1. Open [TexDrift_P2_Refinement_Colab.ipynb](../scripts/TexDrift_P2_Refinement_Colab.ipynb) and select a GPU runtime under Runtime → Change runtime type.
2. Run the GPU and dependency cell. Run the upload cell and choose exactly `data/p2/fabrid-v5-training.zip` and `data/p2/verified-colab-archive/best.pt`. Upload directly to the runtime. The latter must be the verified version-1 checkpoint. Do not upload the CPU-smoke checkpoint, the baseline result ZIP, or protected cohorts.
3. Run the embedded module cells and training cell. Checksums, class mapping and both frozen seed-42 manifests are verified before training. Expect roughly 20–25 minutes on a comparable T4, excluding setup and transfer.
4. Run the last cell. Save `texdrift-yolo11n-refinement-results.zip` under `data/p2`. Keep the baseline ZIP and checkpoint in place. The new ZIP contains best and last checkpoints, loss and metric history, resolved arguments, training logs, parent checkpoint checksum, runtime and validation evidence.

Training uses a fresh AdamW optimizer at initial LR 0.0003 for 20 epochs at 640px, batch 8, seed 42. Mosaic is disabled. Scale is 0.15 and translation 0.05. The baseline's major unchanged augmentation, scheduler and training settings are explicit in the notebook. The warm-up bias LR is zero to keep the warm-up conservative. This is a combined refinement, so the experiment cannot attribute any improvement to one change.

## Import and compare

Upload the distinct result ZIP through Training and confirm that it came from the trusted owner run. Wait for the job to reach `validated`. The existing flow recomputes metrics locally and registers the candidate as a separate MLflow version. Confirm both the parent SHA-256 and the new version are present. Do not activate it during the comparison.

Both local evaluations use the full 374-image train-validation cohort, 640px, batch 4, confidence 0.001 for AP and NMS IoU 0.7. The negative-image check uses confidence 0.25. Compare both runs' overall and per-class precision, recall, mAP@50 and mAP@50:95, as well as affected negative images and false-positive boxes.

Rebuild the worker image to make the separate read-only comparator available. This does not recreate the live worker or change deployment state. Replace `<candidate-run-id>` with the TexDrift ID of the validated run:

```powershell
docker compose build worker
docker compose run --rm --no-deps worker python -m texdrift.refinement_comparison <candidate-run-id> /models/refinement-comparison.json
```

The comparator benchmarks both models on the same frozen 24 training-validation images with batch-one inference, three warm-ups per model, two CPU threads, 640px, confidence 0.25 and NMS IoU 0.7. It alternates model order across image pairs, verifies stored local metric configurations, and reports median and p95 latency. Report added training time from the refinement runtime, with the baseline time and device for context. The calculation only reads the two checkpoints and allowed validation data.

## Selection rule

Recommend candidate review only if **all** gates pass. Changes below are absolute versus version 1.

| Gate | Requirement |
|---|---|
| Primary quality | mAP@50:95 improves by at least 0.010. |
| Overall guardrails | mAP@50 falls by no more than 0.005. Precision and recall each fall by no more than 0.020. |
| Priority classes | Needle-mark recall or missing-yarn precision improves by at least 0.030, with neither falling by more than 0.020. |
| Defect-free images | At most two additional negative images with a prediction and at most three additional false-positive boxes, across the same 80 negatives. |
| CPU latency | Candidate p95 is at most 500 ms and at most 125% of the paired version-1 p95. |

Inspect the remaining per-class results for material regressions, even if the gates pass. Retain version 1 when the gates fail or the evidence is inconclusive. A passing result supports owner review, with any deployment change subject to a separate approval. The current P2 activation guard deliberately blocks replacement. These thresholds are practical study criteria and do not establish statistical significance on this group-limited validation cohort. Promotion and final evaluation labels remain sealed.

