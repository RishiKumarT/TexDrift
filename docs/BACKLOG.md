# Backlog

These deferred items are nonblocking at P5 closeout. The P5 regression reported 109 existing deprecation warnings.

| Item | Evidence and follow-up |
|---|---|
| Pillow deprecation | The existing suite warning count includes 108 from `Image.getdata()`. Migrate to `get_flattened_data()` before Pillow 14 and verify identical difference hashes and partition membership. |
| Starlette and AnyIO deprecation | The existing suite warning count includes one from the FastAPI test client about the `BlockingPortal` alias. Check compatible dependency updates when revisiting the backend lock. |
| FabriD import latency | The worker reported about 788 seconds of task execution for 3,166 images. Profile the archive and bind-mount I/O if repeated imports become a bottleneck. |
| Capture-group confidence | The archive lacks comprehensive specimen or roll identifiers. Filename proxies and perceptual hash candidates can over-group similar textures or miss related captures. Report this uncertainty and use group-level support when interpreting evaluation. |
| Small adaptation and replay cohorts | Some classes have only three inferred positive groups in these partitions. Report per-class support and group-aware uncertainty before making recovery claims. |
| Local worker process identity | Celery logged that the worker runs as root inside its local container. Revisit an unprivileged user and bind-mount permissions if the project moves beyond the local capstone environment. |
| Release licensing | The owner accepted AGPL-3.0 subject to university and capstone-team approval. Obtain confirmation before release. |
| MLflow model-version detail endpoint | With MLflow 3.8.1 and the current PostgreSQL driver, individual version lookup returns HTTP 400 because the version binds as text for an integer column. Registry search, registered-model lookup, tracked runs, checkpoint downloads and TexDrift deployment work. Revisit only if a later workflow needs the version-detail endpoint. |
