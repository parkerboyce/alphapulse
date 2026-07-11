"""Cosine similarity + greedy online clustering over unit vectors.

Dependency-light (numpy only) so it runs in mock mode without scikit-learn. Used
for duplicate-post detection (high threshold) and theme discovery (lower
threshold). Deterministic: input order fully determines cluster assignment.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def cosine_matrix(vectors: np.ndarray) -> np.ndarray:
    """Pairwise cosine similarity for unit-normalized rows (n, n)."""
    if vectors.size == 0:
        return np.zeros((0, 0), dtype=np.float32)
    return vectors @ vectors.T


@dataclass
class Cluster:
    id: int
    members: list[int] = field(default_factory=list)  # indices into the input
    centroid: np.ndarray | None = None


def greedy_cluster(vectors: np.ndarray, threshold: float) -> list[int]:
    """Assign each row to a cluster; returns a label per row.

    Online nearest-centroid: for each item, join the most-similar existing
    cluster whose centroid similarity ≥ threshold, else start a new cluster.
    Centroids are running means (re-normalized), giving stable, explainable
    groups without external clustering deps.
    """
    n = vectors.shape[0]
    labels = [-1] * n
    centroids: list[np.ndarray] = []
    counts: list[int] = []

    for i in range(n):
        v = vectors[i]
        best, best_sim = -1, threshold
        for c, centroid in enumerate(centroids):
            sim = float(np.dot(v, centroid))
            if sim >= best_sim:
                best, best_sim = c, sim
        if best == -1:
            centroids.append(v.copy())
            counts.append(1)
            labels[i] = len(centroids) - 1
        else:
            k = counts[best]
            merged = (centroids[best] * k + v) / (k + 1)
            norm = float(np.linalg.norm(merged))
            centroids[best] = merged / norm if norm > 0 else merged
            counts[best] = k + 1
            labels[i] = best
    return labels
