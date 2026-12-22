import logging
import os

from celery import Celery
from sqlalchemy import update

from texdrift.db import ARTIFACT_ROOT, EVALUATION_ROOT, INBOX_ROOT, Dataset, Session
from texdrift.datasets import materialize
from texdrift.schemas import ImportSpec

logger = logging.getLogger(__name__)
celery = Celery("texdrift", broker=os.getenv("CELERY_BROKER_URL", "amqp://guest:guest@localhost//"))
celery.conf.imports = ("texdrift.model_jobs", "texdrift.replay_jobs", "texdrift.research_jobs", "texdrift.cpu_jobs")
celery.conf.update(
    task_ignore_result=True,
    broker_connection_retry_on_startup=True,
    # RabbitMQ requires temporary control and event queues to be exclusive.
    control_queue_exclusive=True,
    event_queue_exclusive=True,
)


@celery.task(name="texdrift.import_dataset")
def import_dataset(dataset_id):
    with Session.begin() as session:
        claimed = session.execute(
            update(Dataset)
            .where(Dataset.id == dataset_id, Dataset.status == "queued")
            .values(status="running", error=None)
        ).rowcount
        if not claimed:
            return
        spec = ImportSpec.model_validate(session.get(Dataset, dataset_id).spec)
    try:
        report = materialize(spec, INBOX_ROOT, ARTIFACT_ROOT / dataset_id, EVALUATION_ROOT / dataset_id)
        status = "invalid" if report["errors"] else "ready"
        error = None
    except (ValueError, KeyError, OSError, TypeError) as exc:
        logger.warning("dataset_import_invalid dataset_id=%s error=%s", dataset_id, exc)
        report, status, error = None, "invalid", str(exc)[:500]
    except Exception:
        logger.exception("dataset_import_failed dataset_id=%s", dataset_id)
        report, status, error = None, "failed", "Import failed. Check worker logs."
    with Session.begin() as session:
        row = session.get(Dataset, dataset_id)
        row.status, row.report, row.error = status, report, error
    logger.info("dataset_import_finished dataset_id=%s status=%s", dataset_id, status)
