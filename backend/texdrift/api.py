import json
import logging
import os
from uuid import UUID, uuid4

from fastapi import FastAPI, HTTPException, Query, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from kombu.exceptions import OperationalError
from sqlalchemy import select, text
from sqlalchemy.exc import SQLAlchemyError

from texdrift.adaptation_api import router as adaptation_router
from texdrift.adaptation_jobs_api import router as adaptation_jobs_router
from texdrift.datasets import within
from texdrift.db import ARTIFACT_ROOT, Dataset, Session
from texdrift.drift_api import router as drift_router
from texdrift.model_api import router as model_router
from texdrift.replay_api import router as replay_router
from texdrift.schemas import ImportSpec
from texdrift.tasks import celery, import_dataset

app = FastAPI(title="TexDrift")
app.include_router(model_router)
app.include_router(replay_router)
app.include_router(drift_router)
app.include_router(adaptation_router)
app.include_router(adaptation_jobs_router)
frontend_port = int(os.getenv("FRONTEND_PORT", "5174"))
app.add_middleware(
    CORSMiddleware,
    allow_origins=[f"http://{host}:{frontend_port}" for host in ("localhost", "127.0.0.1")],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)
logger = logging.getLogger(__name__)
PREFIX = "/api/v1/datasets"
BROWSABLE = {"train", "train_val", "development"}


@app.exception_handler(SQLAlchemyError)
async def database_error(request, exc):
    logger.error("database_error path=%s", request.url.path, exc_info=exc)
    return JSONResponse(status_code=503, content={"detail": "Database unavailable"})


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/version")
def version():
    return {"release": os.getenv("TEXDRIFT_RELEASE", "development")}


@app.get("/ready")
def ready():
    with Session() as session:
        session.execute(text("SELECT 1 FROM datasets LIMIT 1"))
    try:
        with celery.connection_for_write(connect_timeout=3) as connection:
            connection.connect()
    except OperationalError as exc:
        raise HTTPException(503, "Broker unavailable") from exc
    return {"status": "ready"}


def describe(row):
    metadata = {key: row.spec[key] for key in ("name", "version", "source", "license", "format")}
    return {"id": row.id, "status": row.status, "error": row.error, "report": row.report, **metadata}


def lookup(dataset_id):
    with Session() as session:
        row = session.get(Dataset, str(dataset_id))
        if row is None:
            raise HTTPException(404, "Dataset not found")
        return row


@app.post(f"{PREFIX}/import", status_code=202)
def register(spec: ImportSpec, response: Response):
    row = Dataset(id=str(uuid4()), status="queued", spec=spec.model_dump(mode="json"))
    with Session.begin() as session:
        session.add(row)
    try:
        dispatch(row.id)
    except HTTPException:
        logger.warning("dataset_dispatch_pending dataset_id=%s", row.id)
    response.headers["Location"] = f"{PREFIX}/{row.id}"
    return describe(row)


def dispatch(dataset_id):
    try:
        import_dataset.apply_async(args=[str(dataset_id)], retry=False)
    except OperationalError as exc:
        raise HTTPException(503, "Broker unavailable. The queued import can be dispatched again.") from exc


@app.post(f"{PREFIX}/{{dataset_id}}/dispatch", status_code=202)
def redispatch(dataset_id: UUID):
    row = lookup(dataset_id)
    if row.status != "queued":
        raise HTTPException(409, "Only queued imports can be dispatched")
    dispatch(dataset_id)
    return describe(row)


@app.get(PREFIX)
def list_datasets():
    with Session() as session:
        return [describe(row) for row in session.scalars(select(Dataset).order_by(Dataset.id))]


@app.get(f"{PREFIX}/{{dataset_id}}")
def retrieve(dataset_id: UUID):
    return describe(lookup(dataset_id))


def root_for(dataset_id):
    if lookup(dataset_id).status != "ready":
        raise HTTPException(409, "Dataset import is not ready")
    return ARTIFACT_ROOT / str(dataset_id)


@app.get(f"{PREFIX}/{{dataset_id}}/samples")
def sample_list(dataset_id: UUID, partition: str = "train", offset: int = Query(0, ge=0),
                limit: int = Query(12, ge=1, le=50)):
    if partition not in BROWSABLE:
        raise HTTPException(404, "Partition unavailable for browsing")
    root = root_for(dataset_id)
    rows = json.loads((root / f"{partition}.json").read_text(encoding="utf-8"))
    representatives = {}
    for row in rows:
        for category in {box[0] for box in row["boxes"]} or {-1}:
            representatives.setdefault(category, row["id"])
    first = set(representatives.values())
    rows.sort(key=lambda row: row["id"] not in first)
    return {
        "total": len(rows),
        "items": [
            {key: row[key] for key in ("id", "width", "height", "boxes", "partition")}
            for row in rows[offset:offset + limit]
        ],
    }


@app.get(f"{PREFIX}/{{dataset_id}}/images/{{partition}}/{{sample_id}}")
def sample_image(dataset_id: UUID, partition: str, sample_id: str):
    if partition not in BROWSABLE or len(sample_id) != 24 or any(c not in "0123456789abcdef" for c in sample_id):
        raise HTTPException(404, "Sample not found")
    root = root_for(dataset_id)
    candidates = list((root / "images" / partition).glob(f"{sample_id}.*"))
    if len(candidates) != 1:
        raise HTTPException(404, "Sample not found")
    return FileResponse(within(root, candidates[0]))


@app.get(f"{PREFIX}/{{dataset_id}}/export")
def export(dataset_id: UUID):
    return FileResponse(root_for(dataset_id) / "data.yaml", filename="data.yaml")
