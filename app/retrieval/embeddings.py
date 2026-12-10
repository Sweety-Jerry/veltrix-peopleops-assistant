"""CPU-compatible embedding model wrapper using Sentence Transformers."""

from __future__ import annotations

import logging
from typing import Protocol

import numpy as np

logger = logging.getLogger(__name__)


class EmbeddingProvider(Protocol):
    """Protocol for text embedding providers."""

    @property
    def dimension(self) -> int: ...

    def encode(self, texts: list[str]) -> np.ndarray:
        """Encode texts into L2-normalized float32 embeddings of shape (n, dim)."""
        ...


class SentenceTransformerEmbedder:
    """Local CPU SentenceTransformers embedding provider."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        from sentence_transformers import SentenceTransformer

        logger.info("loading_embedding_model", extra={"model": model_name, "device": "cpu"})
        self._model = SentenceTransformer(model_name, device="cpu")
        self._dimension = int(self._model.get_sentence_embedding_dimension() or 384)

    @property
    def dimension(self) -> int:
        return self._dimension

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dimension), dtype=np.float32)
        vectors = self._model.encode(
            texts,
            batch_size=32,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return np.asarray(vectors, dtype=np.float32)
