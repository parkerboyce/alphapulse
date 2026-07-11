"""Duplicate / near-duplicate post clustering.

Embeds each kept post and greedily groups high-similarity posts (reposts,
copy-paste pumps, cross-posts). Each post gets a stable ``cluster_id`` (the
lowest post id in its group). Downstream, a ticker's signals are collapsed to
one-per-cluster so coordinated duplication can't inflate mention counts.
"""

from __future__ import annotations

from app.config import settings
from app.services.embeddings import get_embedding_backend, greedy_cluster
from app.services.scoring import PostSignal


def cluster_posts(posts: list[tuple[int, str]], threshold: float | None = None) -> dict[int, str]:
    """Map each post id → a cluster id string. Near-duplicates share a cluster."""
    if not posts:
        return {}
    thresh = settings.cluster_similarity_threshold if threshold is None else threshold
    embedder = get_embedding_backend()
    vectors = embedder.embed([text for _, text in posts])
    labels = greedy_cluster(vectors, thresh)

    # Representative = smallest post id in each label group (stable & explainable).
    reps: dict[int, int] = {}
    for (pid, _), lab in zip(posts, labels, strict=True):
        reps[lab] = min(reps.get(lab, pid), pid)
    return {pid: f"cl_{reps[lab]}" for (pid, _), lab in zip(posts, labels, strict=True)}


def count_duplicate_clusters(cluster_map: dict[int, str]) -> int:
    """Number of clusters containing more than one post."""
    sizes: dict[str, int] = {}
    for cid in cluster_map.values():
        sizes[cid] = sizes.get(cid, 0) + 1
    return sum(1 for n in sizes.values() if n > 1)


def dedupe_signals_by_cluster(
    signals: list[PostSignal], cluster_map: dict[int, str]
) -> list[PostSignal]:
    """Collapse a ticker's signals to the best (highest-quality) per cluster."""
    best: dict[str, PostSignal] = {}
    for sig in signals:
        cid = cluster_map.get(sig.post_id, f"post_{sig.post_id}")
        cur = best.get(cid)
        if cur is None or sig.quality_score > cur.quality_score:
            best[cid] = sig
    return list(best.values())
