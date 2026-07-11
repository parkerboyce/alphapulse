"""Celery application for asynchronous, scheduled pipeline execution.

Broker/result backend default to Redis (``REDIS_URL``). In dev/test,
``CELERY_EAGER=true`` runs tasks inline with **no broker required**, so the same
code path is exercised everywhere.

Run the workers (needs Redis + ``CELERY_EAGER=false``):

    alphapulse worker      # process tasks
    alphapulse beat        # periodic scheduler (fires the pipeline every N sec)
"""

from __future__ import annotations

from celery import Celery

from app.config import settings
from app.core import configure_logging

configure_logging()

celery_app = Celery(
    "alphapulse",
    broker=settings.redis_url,
    backend=settings.redis_url,
)

celery_app.conf.update(
    task_always_eager=settings.celery_eager,
    task_eager_propagates=True,
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    timezone="UTC",
    enable_utc=True,
    beat_schedule={
        "run-core-pipeline": {
            "task": "app.tasks.run_pipeline_task",
            "schedule": float(settings.celery_beat_interval_seconds),
        }
    },
)

# Import tasks so they register on the app (kept at bottom to avoid a cycle).
import app.tasks  # noqa: E402,F401
