FROM python:3.12-slim
RUN pip install --no-cache-dir mlflow==3.8.1 SQLAlchemy==2.0.45 alembic==1.18.1 psycopg[binary]==3.3.2 \
    && pip check \
    && python -c "from sqlalchemy.pool import FallbackAsyncAdaptedQueuePool; from mlflow.store.tracking.sqlalchemy_store import SqlAlchemyStore; SqlAlchemyStore('sqlite:///:memory:', '/tmp')"
