# Data model and API design

| Entity | Required fields or constraints |
|---|---|
| DatasetVersion / Sample | Source/version, license, archive digest, manifest digest, class map. Sample stores source/group ID, dimensions, box artifact and partition. Immutable once sealed. |
| Stream / Inspection | Ordered manifest and clock, source kind and scenario. Unique stream and sequence. Record model ID, deployment generation, latency, box artifact and input reference. |
| Baseline / Observation | Baseline key, extractor/config versions, cohort and fit artifacts. Observation links inspection, signal values, missingness and separately timed label release. |
| DriftEvent / Decision | Stream episode, positions, signal family, detector/config, evidence, severity and status. Decision holds as-of position, eligible/rejected actions, costs, evidence IDs and policy version. |
| Job / TrainingRun | Idempotency key, lease, status, progress, run origin, dataset/config/parent, elapsed time, device and MLflow run ID. |
| ModelVersion / Validation | Checkpoint/calibrator hashes, registry ID, parent, class map, lifecycle state. Validation binds candidate, incumbent, manifest, thresholds and metrics. |
| Deployment / History | Singleton per inspection environment, active version and monotonic generation. History records actor, old/new IDs, cause and timestamp. |
| EvaluationRun | Manifest, policy/config, label schedule, strategy, seed, metrics and artifact references. |

Use UUIDs, UTC timestamps and foreign keys. Store queryable status and lineage as typed columns, and finite versioned evidence in JSONB. Boxes use pixel xyxy, score and class ID with recorded dimensions. Use managed artifact IDs rather than user paths. Archive uploads have size and path traversal checks.

| API under /api/v1 | Operation |
|---|---|
| POST /datasets/import, GET /datasets/{id} | Queue import and return validation and split reports |
| POST /training, GET /training/{id} | Submit typed local or external training request and read lineage |
| GET /training/{id}/export, POST /training/{id}/import | Export manifest bundle and attach trusted external outputs |
| POST /inspections, POST /streams, GET /streams/{id}/inspections | Submit image/replay and page results by sequence |
| POST /streams/{id}/labels | Release available audit or adaptation labels with explicit cohort |
| GET /drift-events, GET /decisions | Filter timeline by stream, generation and status |
| GET /models, POST /models/{id}/validate | List versions and queue independent validation |
| POST /models/{id}/promote, POST /models/{id}/rollback | Change deployment with expected generation and reason |
| GET /deployment, GET /jobs/{id}, GET /evaluations/{id} | Read deployment, job and comparison summaries |

Commands that queue work return 202 and a job URL. Use structured validation errors, 409 for stale generations or invalid transitions and stable pagination. Jobs expose queued, running, awaiting external, succeeded and failed states. Define request and response schemas in OpenAPI. Keep final scoring labels outside service and export access.
