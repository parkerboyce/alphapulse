"""Emerging-theme detection via embedding clustering.

Groups a run's substantive posts into thematic clusters (embeddings + greedy
cosine clustering), labels each by its top salient terms, and measures growth
vs the previous run to flag *emerging* themes. Persists a
:class:`ThemeSnapshot` per theme per run.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from app.config import settings
from app.core import get_logger
from app.models import PipelineRun, ThemeSnapshot
from app.models.enums import RunStatus
from app.services.embeddings import get_embedding_backend, greedy_cluster
from app.services.embeddings.text_utils import tokenize

log = get_logger(__name__)


@dataclass
class ThemeDoc:
    post_id: int
    text: str
    tickers: list[str] = field(default_factory=list)
    net_sentiment: float = 0.0  # bullish - bearish, roughly -1..1


@dataclass
class DetectedTheme:
    label: str
    size: int
    prev_size: int
    velocity: float
    is_emerging: bool
    avg_sentiment: float
    top_terms: list[str]
    tickers: list[str]
    example_post_ids: list[int]


def _label_for(texts: list[str], tickers: list[str], top_terms: list[str]) -> str:
    """Prefer a dominant ticker as the label; else the top two salient terms."""
    if tickers:
        tk = Counter(tickers).most_common(1)[0]
        # If a ticker appears in a majority of docs, it's the cleanest label.
        if tk[1] >= max(2, len(texts) // 2):
            return tk[0]
    return " / ".join(top_terms[:2]) if top_terms else "misc"


def _previous_sizes(session: Session, current_run_id: int) -> dict[str, int]:
    prev_run_id = session.scalar(
        select(PipelineRun.id)
        .where(PipelineRun.id < current_run_id)
        .where(PipelineRun.status == RunStatus.SUCCESS.value)
        .order_by(desc(PipelineRun.id))
        .limit(1)
    )
    if prev_run_id is None:
        return {}
    rows = session.execute(
        select(ThemeSnapshot.label, ThemeSnapshot.size).where(ThemeSnapshot.run_id == prev_run_id)
    ).all()
    return dict(rows)


def detect_and_store_themes(
    session: Session, run_id: int, docs: list[ThemeDoc]
) -> list[DetectedTheme]:
    """Cluster docs into themes, compute growth, persist snapshots."""
    if len(docs) < settings.theme_min_cluster_size:
        return []

    embedder = get_embedding_backend()
    vectors = embedder.embed([d.text for d in docs])
    labels = greedy_cluster(vectors, settings.theme_similarity_threshold)

    groups: dict[int, list[int]] = {}
    for idx, lab in enumerate(labels):
        groups.setdefault(lab, []).append(idx)

    prev_sizes = _previous_sizes(session, run_id)
    detected: list[DetectedTheme] = []
    used_labels: set[str] = set()

    for members in groups.values():
        if len(members) < settings.theme_min_cluster_size:
            continue
        group_docs = [docs[i] for i in members]
        texts = [d.text for d in group_docs]

        term_counts = Counter(tok for t in texts for tok in tokenize(t))
        top_terms = [w for w, _ in term_counts.most_common(6)]
        tickers_flat = [tk for d in group_docs for tk in d.tickers]
        ticker_rank = [tk for tk, _ in Counter(tickers_flat).most_common(6)]

        label = _label_for(texts, tickers_flat, top_terms)
        # Ensure label uniqueness within a run (UniqueConstraint on run_id,label).
        base_label = label
        suffix = 2
        while label in used_labels:
            label = f"{base_label} ({suffix})"
            suffix += 1
        used_labels.add(label)

        size = len(members)
        prev = prev_sizes.get(base_label, 0)
        velocity = round(size / prev, 3) if prev > 0 else float(size)
        is_emerging = (prev == 0) or (velocity >= settings.emerging_theme_growth)
        avg_sent = round(sum(d.net_sentiment for d in group_docs) / size, 3)

        session.add(
            ThemeSnapshot(
                run_id=run_id,
                label=label,
                size=size,
                prev_size=prev,
                velocity=velocity,
                is_emerging=is_emerging,
                avg_sentiment=avg_sent,
                top_terms=top_terms,
                tickers=ticker_rank,
                example_post_ids=[d.post_id for d in group_docs[:5]],
            )
        )
        detected.append(
            DetectedTheme(
                label=label,
                size=size,
                prev_size=prev,
                velocity=velocity,
                is_emerging=is_emerging,
                avg_sentiment=avg_sent,
                top_terms=top_terms,
                tickers=ticker_rank,
                example_post_ids=[d.post_id for d in group_docs[:5]],
            )
        )

    detected.sort(key=lambda t: (t.is_emerging, t.size), reverse=True)
    log.info(
        "themes.detected",
        run_id=run_id,
        themes=len(detected),
        emerging=sum(1 for t in detected if t.is_emerging),
    )
    return detected
