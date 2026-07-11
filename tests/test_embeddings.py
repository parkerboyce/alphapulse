"""Mock embeddings + greedy clustering."""

from __future__ import annotations

import numpy as np
from app.services.embeddings import MockEmbeddingBackend, greedy_cluster


def test_embeddings_are_unit_vectors_and_deterministic():
    be = MockEmbeddingBackend(dim=128)
    a = be.embed(["NVDA datacenter AI GPU demand"])
    b = be.embed(["NVDA datacenter AI GPU demand"])
    assert a.shape == (1, 128)
    assert np.allclose(a, b)  # deterministic
    assert abs(float(np.linalg.norm(a[0])) - 1.0) < 1e-5  # unit length


def test_similar_texts_are_closer_than_dissimilar():
    be = MockEmbeddingBackend(dim=256)
    v = be.embed(
        [
            "NVDA datacenter AI GPU demand compounding",
            "NVDA AI datacenter growth strong demand",
            "LMT RTX defense backlog dividends breakout",
        ]
    )
    sim_related = float(np.dot(v[0], v[1]))
    sim_unrelated = float(np.dot(v[0], v[2]))
    assert sim_related > sim_unrelated


def test_greedy_cluster_groups_duplicates():
    be = MockEmbeddingBackend(dim=256)
    texts = [
        "MSTR is a leveraged bitcoin bet reflexive upside",
        "MSTR is a leveraged bitcoin bet reflexive upside",  # duplicate
        "SMCI cup and handle RSI MACD breakout setup",
    ]
    labels = greedy_cluster(be.embed(texts), threshold=0.9)
    assert labels[0] == labels[1]  # duplicates cluster together
    assert labels[2] != labels[0]  # distinct topic separates


def test_empty_input():
    assert MockEmbeddingBackend().embed([]).shape == (0, 256)
    assert greedy_cluster(np.zeros((0, 8), dtype=np.float32), 0.8) == []
