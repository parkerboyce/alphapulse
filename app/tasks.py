"""Celery tasks wrapping the core pipeline.

Each task manages its own DB session/transaction. Returned dicts are JSON-safe
so results can be stored in the Redis result backend and inspected.
"""

from __future__ import annotations

from typing import Any

from app.core import get_logger
from app.database import init_db, session_scope
from app.pipelines import run_pipeline
from app.worker import celery_app

log = get_logger(__name__)


@celery_app.task(name="app.tasks.run_pipeline_task", bind=True, max_retries=2)
def run_pipeline_task(self: Any, post_limit: int | None = None) -> dict[str, int]:
    """Run one full pipeline pass. Scheduled by Celery beat every N seconds."""
    init_db()
    try:
        with session_scope() as session:
            result = run_pipeline(session, post_limit=post_limit)
        return result.__dict__
    except Exception as exc:  # pragma: no cover - retry path
        log.error("task.run_pipeline.failed", error=str(exc))
        raise self.retry(exc=exc, countdown=10) from exc
