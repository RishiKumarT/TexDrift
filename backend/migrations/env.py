from alembic import context

from texdrift.adaptation_jobs_store import AdaptationJob  # noqa: F401
from texdrift.adaptation_store import AdaptationApproval, AdaptationDecision, AdaptationLabel  # noqa: F401
from texdrift.db import DATABASE_URL, Base, engine
from texdrift.drift_api import DriftAnalysis  # noqa: F401
from texdrift.model_store import Deployment, DeploymentChange, TrainingRun  # noqa: F401
from texdrift.replay_store import ReplayEvent, ReplayReference, ReplaySession  # noqa: F401

if context.is_offline_mode():
    context.configure(url=DATABASE_URL, target_metadata=Base.metadata, literal_binds=True)
    with context.begin_transaction():
        context.run_migrations()
else:
    with engine.connect() as connection:
        context.configure(connection=connection, target_metadata=Base.metadata)
        with context.begin_transaction():
            context.run_migrations()
