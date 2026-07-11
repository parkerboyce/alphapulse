"""Emerging-theme detection."""

from __future__ import annotations

from app.database.base import utcnow
from app.models import PipelineRun, ThemeSnapshot
from app.models.enums import RunStatus
from app.services.themes import ThemeDoc, detect_and_store_themes
from sqlalchemy import select


def _run(session) -> PipelineRun:
    run = PipelineRun(started_at=utcnow(), status=RunStatus.SUCCESS.value)
    session.add(run)
    session.flush()
    return run


def _docs() -> list[ThemeDoc]:
    ai = [
        ThemeDoc(i, "NVDA datacenter AI GPU demand compounding blackwell", ["NVDA"], 0.6)
        for i in range(1, 4)
    ]
    defense = [
        ThemeDoc(i, "LMT RTX defense backlog dividends breakout geopolitics", ["LMT", "RTX"], 0.3)
        for i in range(4, 7)
    ]
    return ai + defense


def test_detects_and_persists_themes(session):
    run = _run(session)
    themes = detect_and_store_themes(session, run.id, _docs())
    session.flush()

    assert len(themes) >= 2
    persisted = session.scalars(select(ThemeSnapshot).where(ThemeSnapshot.run_id == run.id)).all()
    assert len(persisted) == len(themes)
    # First run has no history → every theme is emerging.
    assert all(t.is_emerging for t in themes)
    labels = {t.label for t in themes}
    assert any("NVDA" in lbl or "nvda" in lbl.lower() for lbl in labels)


def test_below_min_cluster_size_returns_nothing(session):
    run = _run(session)
    themes = detect_and_store_themes(session, run.id, [ThemeDoc(1, "lonely post", [], 0.0)])
    assert themes == []


def test_theme_growth_across_runs(session):
    run1 = _run(session)
    detect_and_store_themes(session, run1.id, _docs())
    session.flush()

    run2 = _run(session)
    # Same themes again → velocity ~1.0, no longer "emerging" via growth.
    themes2 = detect_and_store_themes(session, run2.id, _docs())
    session.flush()
    assert themes2  # still detected
    # At least one theme now has recorded prior history.
    assert any(t.prev_size > 0 for t in themes2)
