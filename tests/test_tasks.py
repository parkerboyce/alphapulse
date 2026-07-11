"""Celery task runs the pipeline (eager, no broker)."""

from __future__ import annotations

from app.tasks import run_pipeline_task


def test_run_pipeline_task_eager():
    # .apply() executes locally/synchronously regardless of broker config.
    result = run_pipeline_task.apply(kwargs={"post_limit": 15}).get()
    assert isinstance(result, dict)
    assert result["posts_collected"] > 0
    assert "themes_detected" in result
    assert "duplicate_clusters" in result
    assert "emerging_themes" in result
