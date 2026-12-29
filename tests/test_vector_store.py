"""Tests for FAISS vector indexing, semantic retrieval, persistence, and safe deletion."""

from __future__ import annotations

from pathlib import Path

from langchain_core.documents import Document

from core.text_processor import TextProcessor
from core.vector_store import FinancialVectorStore
from models.financial_schemas import LoadedDocument


def test_faiss_build_search_and_metadata(loaded_sample_report: LoadedDocument, fake_embeddings) -> None:
    processor = TextProcessor(chunk_size=800, chunk_overlap=150)
    chunks = processor.chunk_document(loaded_sample_report)

    store = FinancialVectorStore(embedding_service=fake_embeddings, model_name="test-stub")
    added = store.build_from_documents(chunks)
    assert added == len(chunks)
    assert store.is_ready

    hits = store.search("cybersecurity competition risks", top_k=3)
    assert len(hits) == 3
    assert any("risk" in h.content.lower() for h in hits)
    assert all(h.document_name == "acme_corp_fy2025_report.txt" for h in hits)
    assert all(h.page_number is not None for h in hits)


def test_faiss_save_and_load_roundtrip(tmp_path: Path, fake_embeddings) -> None:
    docs = [
        Document(
            page_content="Revenue rose 20% to $50M.",
            metadata={"chunk_id": "d1_p1_c1", "doc_id": "d1", "document_name": "a.pdf", "page_number": 1},
        ),
        Document(
            page_content="Major cybersecurity risk could disrupt cloud operations.",
            metadata={"chunk_id": "d2_p2_c1", "doc_id": "d2", "document_name": "b.pdf", "page_number": 2},
        ),
    ]
    store = FinancialVectorStore(embedding_service=fake_embeddings, model_name="test-stub")
    store.build_from_documents(docs)
    store.save(tmp_path)

    reloaded = FinancialVectorStore(embedding_service=fake_embeddings, model_name="test-stub")
    assert reloaded.load(tmp_path) is True
    assert reloaded.total_chunks == 2
    hits = reloaded.search("revenue growth", top_k=1)
    assert hits[0].document_name == "a.pdf"
    assert hits[0].page_number == 1


def test_document_deletion_rebuilds_cleanly(fake_embeddings) -> None:
    docs = [
        Document(
            page_content="Alpha Corp revenue totaled $100M.",
            metadata={"chunk_id": "alpha_1", "doc_id": "alpha", "document_name": "alpha.pdf", "page_number": 1},
        ),
        Document(
            page_content="Beta Corp reported strong cash flow of $40M.",
            metadata={"chunk_id": "beta_1", "doc_id": "beta", "document_name": "beta.pdf", "page_number": 1},
        ),
    ]
    store = FinancialVectorStore(embedding_service=fake_embeddings, model_name="test-stub")
    store.build_from_documents(docs)

    removed = store.remove_document("alpha")
    assert removed == 1
    assert store.total_chunks == 1
    assert "alpha" not in store.get_indexed_doc_ids()

    hits = store.search("Alpha Corp revenue", top_k=4)
    assert all(h.doc_id != "alpha" for h in hits)
    assert all(h.document_name == "beta.pdf" for h in hits)


def test_load_rejects_mismatched_embedding_model(tmp_path: Path, fake_embeddings) -> None:
    docs = [
        Document(
            page_content="Operating income reached $10M.",
            metadata={"chunk_id": "c1", "doc_id": "d1", "document_name": "test.txt", "page_number": 1},
        )
    ]
    store = FinancialVectorStore(embedding_service=fake_embeddings, model_name="model-a")
    store.build_from_documents(docs)
    store.save(tmp_path)

    other = FinancialVectorStore(embedding_service=fake_embeddings, model_name="model-b")
    assert other.load(tmp_path) is False
