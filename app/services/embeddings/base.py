"""Embedding backend interface.

An embedding backend maps texts to L2-normalized vectors so cosine similarity
reduces to a dot product. Used by duplicate-post clustering and emerging-theme
detection. The mock backend is deterministic and dependency-free; the live
backend wraps sentence-transformers.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class EmbeddingBackend(ABC):
    """Maps a list of texts to a (n, dim) float32 array of unit vectors."""

    name: str = "base"
    dim: int = 0

    @abstractmethod
    def embed(self, texts: list[str]) -> np.ndarray:
        """Return unit-normalized embeddings, shape (len(texts), dim)."""
        raise NotImplementedError

    def embed_one(self, text: str) -> np.ndarray:
        """Convenience: embed a single text → shape (dim,)."""
        return self.embed([text])[0]
