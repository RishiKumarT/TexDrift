# Architecture decisions

Phase 0 architecture and development direction are owner-approved. REST polling, the eligibility-gated adaptation policy and the seven-day roadmap are approved. The 2 FPS target and validation guardrails are provisional pending development measurements. Google Colab is preferred, Kaggle is the alternative, and the initial paid compute budget is zero. AGPL-3.0 is accepted subject to university and capstone team approval.

| Decision | Rationale | Reconsider when |
|---|---|---|
| Modular monolith with Celery and RabbitMQ | Reuse Python services in API and worker while keeping CPU-heavy work off HTTP | Measured contention calls for distinct worker slots |
| PostgreSQL deployment authority, MLflow tracking and registry | Transactional model switch with traceable training lineage | Alias mirroring has a concrete dashboard benefit |
| Local artifacts and polling | Single workstation and predictable demo setup | Multi-host deployment is explicitly requested |
| Benchmark YOLO11n before selection | Local latency and small-box recall are workload-specific | Pilot validation fails the CPU or quality gate |
| Fixed visual encoder | Stable input reference across detector updates | Development ablation shows inadequate drift sensitivity or excessive CPU cost |
| Guarded Page-Hinkley is operational for short streams. Responsive ADWIN is a comparator. | Qualification requires a controlled development detection. Page-Hinkley had six qualifying brightness detections and ADWIN had zero. | Evaluate the frozen policy in P8. Keep historical calibration decisions archived. |
| LabelAudit is an independent operational performance source. | Released, class-adjusted below-reference recall is relevant without a visual or prediction alert. | Reassess uncertainty and support rules on a separately approved protocol. |
| Ordered adaptation heuristic | Available evidence warrants eligibility and conservative cost comparisons | Comparable historical candidate runs support uncertainty-aware estimates |
| Independent promotion validation | Protect clean/rare-class performance and prevent training success from changing deployment | Data support cannot satisfy predeclared requirements, requiring an approved experimental redesign |
| Manual export/import for external GPU | Real compute provenance with little integration cost | Repeated runs justify provider orchestration beyond the capstone |

The preferred stack stays in place. Optional deployment features and richer administrative tooling are deferred. Confirm Ultralytics licensing expectations before release or sharing trained weights. [Ultralytics licensing](https://www.ultralytics.com/license)
