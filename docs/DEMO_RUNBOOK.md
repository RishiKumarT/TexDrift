# TexDrift final demo

## Start and verify

```powershell
docker compose build api frontend
if ($LASTEXITCODE) { throw 'Build failed' }
docker compose up -d --no-deps --wait api frontend
if ($LASTEXITCODE) { throw 'Startup failed' }
docker compose exec -T api alembic current
docker compose exec -T api python -m pip check
docker compose exec -T api python -m ruff check .
docker compose exec -T api python -m pytest -q
docker compose exec -T frontend npm run build
```

Open [TexDrift](http://localhost:5174/). Use the existing healthy PostgreSQL, RabbitMQ, Celery and MLflow stack. The established migration head is `0008_deployment_history`.

1. **Datasets**. Open FabriD v5, inspect class balance, negatives, sample boxes and frozen partitions.
2. **Model registry**. Show v1 active at generation 1, v2 inactive, and deployment history. Show v3’s rejected registration and lineage from the research result and MLflow run `70f9b9c455164a488630e7f51b889e1e`.
3. **Inspection and Replay**. Inspect a development image. Open an existing monitored development replay or start one using the pinned P4 reference. Show genuine overlays, model generation, signal graphs and delayed labels.
4. **Monitoring**. Distinguish raw detector alarms, confirmed Page-Hinkley visual events and independent LabelAudit performance episodes. Confirmed visual change alone does not imply performance decline.
5. **Adaptation**. Show an existing retain or collect recommendation, its evidence and estimated costs. Show the separately authorized research job, its measured GPU/CPU costs and failed promotion gates. Keep the label form read-only during the demo unless an operator grants additional samples.
6. **Evaluation**. Present the [verified P8 report](P8_VERIFICATION.md) and the completed `comparison.csv` and `comparison.png` in `data/p2/p8-frozen-v1/`. Show six blocked periodic attempts and the 14 collect-label recommendations. Open the saved outputs without running the protected evaluation again.

Successful promotion and rollback were verified on isolated fixtures. The live application never redeployed a model. The rejected v3 run is not a deployment candidate.
