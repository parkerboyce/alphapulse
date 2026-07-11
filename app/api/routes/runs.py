"""Pipeline run endpoints: history + manual trigger."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.api.schemas import RunOut, RunTriggerResponse
from app.database import get_session
from app.models import PipelineRun
from app.pipelines import run_pipeline
from app.services import queries

router = APIRouter(prefix="/runs", tags=["runs"])


def _serialize(run: PipelineRun) -> RunOut:
    return RunOut(
        id=run.id,
        status=run.status,
        started_at=run.started_at,
        finished_at=run.finished_at,
        posts_collected=run.posts_collected,
        posts_kept=run.posts_kept,
        tickers_found=run.tickers_found,
        analyses_created=run.analyses_created,
        opportunities_created=run.opportunities_created,
        duplicate_clusters=run.duplicate_clusters,
        themes_detected=run.themes_detected,
        emerging_themes=run.emerging_themes,
        news_articles=run.news_articles,
    )


@router.get("", response_model=list[RunOut])
def list_runs(
    limit: int = Query(20, ge=1, le=100),
    session: Session = Depends(get_session),
) -> list[RunOut]:
    return [_serialize(r) for r in queries.run_history(session, limit=limit)]


@router.post("/trigger", response_model=RunTriggerResponse)
def trigger_run(
    limit: int | None = Query(None, description="Posts per subreddit (defaults to config)"),
    async_mode: bool = Query(
        False, description="Dispatch via Celery (needs a worker unless CELERY_EAGER)"
    ),
    session: Session = Depends(get_session),
) -> RunTriggerResponse:
    """Run the pipeline. Synchronous by default; ``async_mode`` dispatches the
    Celery task (runs inline when ``CELERY_EAGER=true``)."""
    if async_mode:
        from app.tasks import run_pipeline_task

        payload = run_pipeline_task.apply(kwargs={"post_limit": limit}).get()
        return RunTriggerResponse(**payload)

    result = run_pipeline(session, post_limit=limit)
    session.commit()
    return RunTriggerResponse(**result.__dict__)
