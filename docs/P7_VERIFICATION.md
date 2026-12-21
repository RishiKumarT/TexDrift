# P7 final integration verification

The owner verified all three Docker builds, healthy API and frontend, successful dependency and Ruff checks, 52 backend tests in 7.97 s with 109 existing nonblocking deprecation warnings, and a successful frontend production build in 1.44 s. The protected P8 evaluator completed on the same project stack. See the [final comparative findings](P8_VERIFICATION.md).

The live promotion guard rejected v3 with HTTP 409 during P6 closeout. YOLO11n v1 stays active at generation 1. Version 2 stays inactive and research version 3 stays rejected in MLflow. Successful promotion and rollback were exercised on isolated fixtures. Live redeployment remains undemonstrated.

## Dashboard checklist

- **Dataset:** FabriD v5 is READY. Inspect a positive sample and a defect-free image, class counts and frozen partition summaries.
- **Registry and inspection:** Verify v1 at generation 1 and the absence of live deployment changes. Inspect a permitted sample and review genuine predictions, latency and model identity.
- **Replay and monitoring:** Use a saved development replay. Confirm sequence order, overlays, reference details, delayed labels, and separate statistical and LabelAudit evidence.
- **Adaptation and research:** Open a saved retain or collect decision. Confirm the display distinguishes recommendations, approved resources and measured consumption. Verify the research job is rejected and shows the two failed promotion gates. Leave the label ledger unchanged during the demonstration.
- **Final comparison:** Open saved P8 outputs only. Check the three strategy outcomes, detector delays, stable false confirmations and matched final-scoring metrics.

## Commit after approval

The index was empty at closeout. Datasets, protected labels, model and encoder weights, credentials and generated P8 outputs are ignored. Stage only project sources and documentation after owner approval, then review the index before committing.

```powershell
git add -- README.md backend docs frontend/src scripts
git diff --cached --check
git diff --cached --stat
git diff --cached --name-only
# Stop if the index contains data, checkpoints, credentials or generated outputs.
git commit -m "feat: complete TexDrift adaptation lifecycle and protected evaluation"
git status --short
git log -1 --oneline
```
