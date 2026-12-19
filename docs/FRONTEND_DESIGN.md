# Frontend design

Use React JavaScript/JSX with Vite, Tailwind, shadcn/ui primitives and Recharts. Provide one navigation sidebar and poll active jobs. Keep controls keyboard accessible and charts paired with tables or textual values. Show timestamps, sample size, model version and provenance beside each metric.

| Workspace | Minimum content and actions |
|---|---|
| Overview | Active model, recent inspections and events, latest measured metrics, pending work |
| Datasets | Version and license, manifest status, class/partition summaries and import errors |
| Training and experiments | Dataset/config selection, run status, CPU or external origin, export/import, real curves and MLflow run link |
| Inspection | Upload or replay selection, ordered frame playback, overlay, version, confidence, source and latency |
| Drift | Signal trace vs reference, warm-up/gaps, raw vs confirmed alerts, labelled evidence and explanations |
| Adaptation | As-of evidence, eligibility and cost, decision reason, job links and outcomes |
| Registry | Parent and provenance, evaluation gates, approve/promote/rollback actions when eligible, history |
| Comparison | Shared scenario filters, strategy and detector tables, detection delay, recovery and cost with support |

Distinguish user images from simulated sequences and synthetic transformations. An external job explicitly shows awaiting export/import and imported metric provenance. Validation, approval and activation have separate status displays. Pending and unsupported metrics render with a reason. Progress uses actual job state. Build simple read-only views as each API lands; defer animation, extensive filters and chart polish.
