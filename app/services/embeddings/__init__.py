"""Embedding service: vectorization + clustering (mock or live)."""

from __future__ import annotations

from app.config import settings
from app.core import get_logger
from app.services.embeddings.base import EmbeddingBackend
from app.services.embeddings.clustering import (
    Cluster,
    cosine_matrix,
    greedy_cluster,
)
from app.services.embeddings.mock_backend import MockEmbeddingBackend

log = get_logger(__name__)

_CACHE: dict[str, EmbeddingBackend] = {}


def get_embedding_backend(backend: str | None = None) -> EmbeddingBackend:
    """Factory: return the configured embedding backend (cached).

    The live backend loads a model once, so we memoize per selection.
    """
    choice = (backend or settings.embedding_backend).lower()
    if choice in _CACHE:
        return _CACHE[choice]

    if choice == "live":
        from app.services.embeddings.live_backend import SentenceTransformerBackend

        be: EmbeddingBackend = SentenceTransformerBackend()
    else:
        be = MockEmbeddingBackend(dim=settings.embedding_dim)
    log.info("embeddings.backend.selected", backend=be.name, dim=be.dim)
    _CACHE[choice] = be
    return be


__all__ = [
    "Cluster",
    "EmbeddingBackend",
    "MockEmbeddingBackend",
    "cosine_matrix",
    "get_embedding_backend",
    "greedy_cluster",
]
