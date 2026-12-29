"""Sentence-Transformer embedding wrapper compatible with LangChain and FAISS."""

from __future__ import annotations

import numpy as np
from langchain_core.embeddings import Embeddings

from utils.logger import get_logger

logger = get_logger(__name__)


class EmbeddingModelError(RuntimeError):
    """Raised when the embedding model fails to load or encode."""


class SentenceTransformerEmbeddingService(Embeddings):
    """Generates normalized dense embeddings using sentence-transformers/all-MiniLM-L6-v2."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: str = "cpu",
        normalize: bool = True,
        batch_size: int = 32,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.normalize = normalize
        self.batch_size = batch_size
        self._model = None
        self._dimension: int | None = None

    def _load_model(self):
        """Lazily load the SentenceTransformer model with clear error reporting."""
        if self._model is not None:
            return self._model
        try:
            from sentence_transformers import SentenceTransformer

            logger.info("Loading embedding model '%s' on device '%s'...", self.model_name, self.device)
            self._model = SentenceTransformer(self.model_name, device=self.device)
            if hasattr(self._model, "get_embedding_dimension"):
                self._dimension = int(self._model.get_embedding_dimension())
            else:
                self._dimension = int(self._model.get_sentence_embedding_dimension())
            logger.info("Embedding model loaded successfully (dim=%d).", self._dimension)
            return self._model
        except Exception as exc:
            msg = (
                f"Failed to load embedding model '{self.model_name}' on device '{self.device}'. "
                f"Ensure internet connectivity for the initial download or that the model is cached locally. "
                f"Details: {exc}"
            )
            logger.error(msg)
            raise EmbeddingModelError(msg) from exc

    @property
    def dimension(self) -> int:
        """Return the embedding vector dimension."""
        if self._dimension is None:
            self._load_model()
        assert self._dimension is not None
        return self._dimension

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of document chunks."""
        if not texts:
            return []
        model = self._load_model()
        try:
            vectors = model.encode(
                texts,
                batch_size=self.batch_size,
                show_progress_bar=False,
                normalize_embeddings=self.normalize,
                convert_to_numpy=True,
            )
            return np.asarray(vectors, dtype=np.float32).tolist()
        except Exception as exc:
            raise EmbeddingModelError(f"Failed to generate document embeddings: {exc}") from exc

    def embed_query(self, text: str) -> list[float]:
        """Embed a single user query."""
        if not text or not text.strip():
            raise ValueError("Query text cannot be empty.")
        model = self._load_model()
        try:
            vector = model.encode(
                [text.strip()],
                show_progress_bar=False,
                normalize_embeddings=self.normalize,
                convert_to_numpy=True,
            )[0]
            return np.asarray(vector, dtype=np.float32).tolist()
        except Exception as exc:
            raise EmbeddingModelError(f"Failed to generate query embedding: {exc}") from exc
