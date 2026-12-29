"""Safe FAISS vector store with JSON metadata persistence and clean rebuild support."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.runnables import RunnableLambda

from models.financial_schemas import RetrievalResult
from utils.logger import get_logger

logger = get_logger(__name__)

INDEX_FILENAME = "index.faiss"
METADATA_FILENAME = "metadata.json"


class VectorStoreError(RuntimeError):
    """Raised on FAISS indexing, compatibility, or persistence errors."""


class FinancialVectorStore:
    """FAISS cosine-similarity vector store using safe binary + JSON persistence.

    Uses IndexFlatIP over L2-normalized vectors so inner product equals exact cosine similarity.
    Metadata is stored strictly as JSON (never Python pickle) to avoid unsafe deserialization.
    """

    def __init__(self, embedding_service: Embeddings, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        self.embedding_service = embedding_service
        self.model_name = model_name
        self.index: faiss.Index | None = None
        self.chunks: list[Document] = []
        self.dimension: int | None = None
        self.last_updated: str | None = None

    @property
    def total_chunks(self) -> int:
        """Number of indexed document chunks."""
        return len(self.chunks)

    @property
    def is_ready(self) -> bool:
        """True if the index is populated and synchronized with stored chunks."""
        return self.index is not None and self.index.ntotal > 0 and self.index.ntotal == len(self.chunks)

    @staticmethod
    def _normalize_matrix(vectors: np.ndarray) -> np.ndarray:
        """Ensure float32 C-contiguous L2-normalized vectors."""
        arr = np.ascontiguousarray(vectors, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms == 0.0, 1.0, norms)
        return arr / norms

    def clear(self) -> None:
        """Reset index and chunk metadata completely."""
        self.index = None
        self.chunks = []
        self.dimension = None
        self.last_updated = None

    def build_from_documents(self, documents: list[Document]) -> int:
        """Build a fresh FAISS index from the given LangChain Documents."""
        self.clear()
        if not documents:
            logger.info("No documents supplied; vector store cleared.")
            return 0
        return self.add_documents(documents)

    def add_documents(self, documents: list[Document]) -> int:
        """Embed and append documents to the FAISS index."""
        if not documents:
            return 0

        texts = [doc.page_content for doc in documents]
        raw_embeddings = self.embedding_service.embed_documents(texts)
        if len(raw_embeddings) != len(documents):
            raise VectorStoreError(
                f"Embedding count mismatch: got {len(raw_embeddings)} vectors for {len(documents)} chunks."
            )

        matrix = self._normalize_matrix(np.asarray(raw_embeddings, dtype=np.float32))
        dim = int(matrix.shape[1])

        if self.index is None:
            self.dimension = dim
            self.index = faiss.IndexFlatIP(dim)
        elif self.dimension != dim:
            raise VectorStoreError(
                f"Embedding dimension mismatch: index expects {self.dimension}, got {dim}."
            )

        self.index.add(matrix)
        self.chunks.extend(documents)
        self.last_updated = datetime.now(timezone.utc).isoformat()
        logger.info("Added %d chunks to FAISS index (total=%d, dim=%d).", len(documents), len(self.chunks), dim)
        return len(documents)

    def remove_document(self, doc_id: str) -> int:
        """Remove all chunks belonging to doc_id and rebuild the index cleanly."""
        remaining = [doc for doc in self.chunks if doc.metadata.get("doc_id") != doc_id]
        removed_count = len(self.chunks) - len(remaining)
        if removed_count == 0:
            return 0
        logger.info("Removing %d chunk(s) for doc_id=%s and rebuilding index...", removed_count, doc_id)
        self.build_from_documents(remaining)
        return removed_count

    def search(
        self,
        query: str,
        top_k: int = 4,
        doc_ids: set[str] | None = None,
    ) -> list[RetrievalResult]:
        """Retrieve top-k most semantically similar chunks with cosine similarity scores."""
        if not self.is_ready or not query or not query.strip():
            return []
        assert self.index is not None

        q_vec = np.asarray(self.embedding_service.embed_query(query.strip()), dtype=np.float32)
        q_mat = self._normalize_matrix(q_vec)

        if self.dimension is not None and q_mat.shape[1] != self.dimension:
            raise VectorStoreError(
                f"Query embedding dimension ({q_mat.shape[1]}) does not match index dimension ({self.dimension})."
            )

        # Over-fetch if filtering by specific document IDs
        fetch_k = self.index.ntotal if doc_ids else min(max(top_k, 1), self.index.ntotal)
        scores, indices = self.index.search(q_mat, fetch_k)

        results: list[RetrievalResult] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.chunks):
                continue
            doc = self.chunks[int(idx)]
            meta = dict(doc.metadata or {})
            if doc_ids and meta.get("doc_id") not in doc_ids:
                continue

            results.append(
                RetrievalResult(
                    chunk_id=str(meta.get("chunk_id", f"chunk_{idx}")),
                    content=doc.page_content,
                    document_name=str(meta.get("document_name", "Unknown Document")),
                    page_number=meta.get("page_number"),
                    source_file=str(meta.get("source_file", "")),
                    doc_id=str(meta.get("doc_id", "")),
                    score=float(score),
                    metadata=meta,
                )
            )
            if len(results) >= top_k:
                break

        return results

    def as_langchain_retriever(self, top_k: int = 4) -> RunnableLambda:
        """Expose a LangChain Runnable retriever returning List[Document]."""

        def _retrieve(query: str) -> list[Document]:
            hits = self.search(query=query, top_k=top_k)
            return [
                Document(
                    page_content=hit.content,
                    metadata={**hit.metadata, "score": hit.score},
                )
                for hit in hits
            ]

        return RunnableLambda(_retrieve)

    def get_indexed_doc_ids(self) -> set[str]:
        """Return the set of distinct doc_ids currently present in the index."""
        return {str(c.metadata.get("doc_id")) for c in self.chunks if c.metadata.get("doc_id")}

    def save(self, directory: Path) -> None:
        """Persist FAISS index and JSON metadata safely to disk."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        index_path = directory / INDEX_FILENAME
        meta_path = directory / METADATA_FILENAME

        if not self.is_ready or self.index is None:
            # Remove stale persisted files if index is empty
            for p in (index_path, meta_path):
                if p.exists():
                    p.unlink()
            return

        faiss.write_index(self.index, str(index_path))
        payload: dict[str, Any] = {
            "model_name": self.model_name,
            "dimension": self.dimension,
            "chunk_count": len(self.chunks),
            "last_updated": self.last_updated or datetime.now(timezone.utc).isoformat(),
            "chunks": [
                {"page_content": doc.page_content, "metadata": doc.metadata}
                for doc in self.chunks
            ],
        }
        tmp_meta = meta_path.with_suffix(".tmp")
        tmp_meta.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp_meta.replace(meta_path)
        logger.info("Saved FAISS index (%d chunks) to %s", len(self.chunks), directory)

    def load(self, directory: Path) -> bool:
        """Load a persisted FAISS index and JSON metadata safely. Returns True if loaded."""
        directory = Path(directory)
        index_path = directory / INDEX_FILENAME
        meta_path = directory / METADATA_FILENAME
        if not index_path.exists() or not meta_path.exists():
            return False

        try:
            payload = json.loads(meta_path.read_text(encoding="utf-8"))
            saved_model = payload.get("model_name")
            if saved_model and saved_model != self.model_name:
                logger.warning(
                    "Saved index used model '%s' but current model is '%s'; rebuild required.",
                    saved_model,
                    self.model_name,
                )
                return False

            index = faiss.read_index(str(index_path))
            raw_chunks = payload.get("chunks", [])
            if index.ntotal != len(raw_chunks):
                logger.warning(
                    "Corrupted index state: FAISS vectors (%d) != metadata entries (%d).",
                    index.ntotal,
                    len(raw_chunks),
                )
                return False

            self.index = index
            self.dimension = int(payload.get("dimension", index.d))
            self.last_updated = payload.get("last_updated")
            self.chunks = [
                Document(page_content=item["page_content"], metadata=item.get("metadata", {}))
                for item in raw_chunks
            ]
            logger.info("Loaded FAISS index (%d chunks, dim=%d) from %s", len(self.chunks), self.dimension, directory)
            return True
        except Exception as exc:
            logger.warning("Failed to load saved FAISS index from %s: %s", directory, exc)
            self.clear()
            return False
