"""Live embedding backend via sentence-transformers.

Constructed only when ``EMBEDDING_BACKEND=live``. Imports the library lazily so
the mock path needs neither torch nor a model download.
"""

from __future__ import annotations

import numpy as np

from app.config import settings
from app.core import get_logger
from app.core.exceptions import BackendNotAvailable
from app.services.embeddings.base import EmbeddingBackend

log = get_logger(__name__)


class SentenceTransformerBackend(EmbeddingBackend):
    name = "live"

    def __init__(self) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - optional extra
            raise BackendNotAvailable(
                "sentence-transformers not installed. Install: pip install 'alphapulse[ml]'"
            ) from exc
        self._model = SentenceTransformer(settings.embedding_model)
        self.dim = int(self._model.get_sentence_embedding_dimension())
        log.info("embeddings.model.loaded", model=settings.embedding_model, dim=self.dim)

    def embed(self, texts: list[str]) -> np.ndarray:  # pragma: no cover - heavy dep
        vecs = self._model.encode(
            texts, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
        )
        return vecs.astype(np.float32)
