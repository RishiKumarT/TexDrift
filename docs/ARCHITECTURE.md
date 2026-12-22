# Architecture

One Python codebase contains dataset, inspection, monitoring, policy, training, registry and evaluation modules. FastAPI accepts commands and serves read models. A Celery worker uses the same application services and consumes RabbitMQ jobs. Compose runs API, worker, RabbitMQ, PostgreSQL, MLflow and the React frontend. Use one worker slot for the minimum demo. Separate inspection and training queues only if the benchmark shows contention, with thread limits for both.

PostgreSQL owns jobs, lineage, decisions and the active-model pointer. MLflow tracks experiments and registered versions using a separate logical database on the same PostgreSQL instance. Store datasets, previews and checkpoints in local persistent volumes. Keep only IDs in queue messages. Browser reads via REST and polls while jobs are active. Use an image sequence and stored overlays for video simulation.

Persist job intent before publish. Retry undispatched jobs and reconcile stale queued jobs on startup or operator retry. Deterministic task keys, atomic claims and leases guard duplicate deliveries. Use temp files and atomic rename before committing artifact references. Expired inspection claims may replay idempotently. Interrupted training becomes failed or explicitly resumed from a verified checkpoint. Process monitoring in strict sequence per stream and rebuild detector state by replaying committed scalars for the current segment after a restart. Unique event keys prevent duplicate alerts on replay.

Retain the requested stack. Use SQLAlchemy and Alembic for schema evolution, OpenCV for image decoding, PyTorch/Ultralytics for model execution, River for online detectors, and NumPy/SciPy/Pandas for statistical summaries and experiments. Keep React JavaScript/JSX, Vite, Tailwind, shadcn/ui and Recharts. Use Pytest, Vitest, Ruff, ESLint and GitHub Actions. Slim the rollout by using polling, one relational source of truth and shared local storage. Distributed serving, object storage, Kubernetes and custom metrics infrastructure add little for the deadline. MLflow serves tracking and registry only. RabbitMQ carries work and does not store application outcomes. [MLflow registry requirements](https://mlflow.org/docs/latest/ml/model-registry/workflow)

## Version 2 lifecycle

Trusted-main checks gate GHCR delivery. The owner deploys a verified commit through Compose. Application rollback pins image digests and checks the existing database schema. PostgreSQL still owns the separate active-model pointer and deployment history.

The approved CPU research job reuses adaptation packages, PostgreSQL reservations, RabbitMQ and Celery. A bounded child process performs YOLO training. The worker records elapsed CPU work and uses the existing independent promotion evaluator. Colab remains a separate T4 execution and verified result-import path. See [P9 verification](P9_VERIFICATION.md).
