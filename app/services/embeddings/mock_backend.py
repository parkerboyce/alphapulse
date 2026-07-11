"""Deterministic mock embedding backend (feature hashing).

Maps text → a fixed-dimension unit vector using the hashing trick: each token is
hashed to a coordinate (with a signed contribution). Texts sharing tokens get
high cosine similarity, which is enough for clustering/theme tests to be
meaningful and fully reproducible — with zero model downloads.

Swap ``EMBEDDING_BACKEND=live`` for real sentence-transformer embeddings; the
interface and normalization are identical.
"""

from __future__ import annotations

import hashlib

import numpy as np

from app.services.embeddings.base import EmbeddingBackend
from app.services.embeddings.text_utils import tokenize


def _hash(token: str) -> int:
    return int(hashlib.md5(token.encode()).hexdigest(), 16)  # non-crypto: stable hashing


class MockEmbeddingBackend(EmbeddingBackend):
    name = "mock"

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for tok in tokenize(text):
                h = _hash(tok)
                idx = h % self.dim
                sign = 1.0 if (h >> 8) & 1 else -1.0
                # Down-weight ultra-common tokens slightly via length heuristic.
                out[row, idx] += sign
            norm = float(np.linalg.norm(out[row]))
            if norm > 0:
                out[row] /= norm
        return out
