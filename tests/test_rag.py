"""Tests for RAG pipeline grounding, source attribution, and missing-credential fallback."""

from __future__ import annotations

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from core.llm_provider import BaseLLMProvider, GroqLLMProvider
from core.rag_pipeline import FinancialRAGPipeline, preprocess_query
from core.text_processor import TextProcessor
from core.vector_store import FinancialVectorStore
from models.financial_schemas import LoadedDocument


class FakeLLMProvider(BaseLLMProvider):
    provider_name = "FakeLLM"
    model_name = "fake-model"

    def __init__(self, reply: str) -> None:
        self._reply = reply

    def is_available(self) -> bool:
        return True

    def get_chat_model(self):
        return GenericFakeChatModel(messages=iter([AIMessage(content=self._reply)]))

    def status_message(self) -> str:
        return "Connected: FakeLLM"


def test_preprocess_query() -> None:
    assert preprocess_query("  What   is\n revenue?  ") == "What is revenue?"


def test_rag_missing_credentials_returns_semantic_fallback(
    loaded_sample_report: LoadedDocument, fake_embeddings
) -> None:
    chunks = TextProcessor(chunk_size=900, chunk_overlap=150).chunk_document(loaded_sample_report)
    store = FinancialVectorStore(embedding_service=fake_embeddings, model_name="test-stub")
    store.build_from_documents(chunks)

    unconfigured = GroqLLMProvider(api_key="")
    pipeline = FinancialRAGPipeline(vector_store=store, llm_provider=unconfigured, top_k=3)
    resp = pipeline.answer("What was the total revenue in FY2025?")

    assert resp.mode == "semantic_fallback"
    assert resp.llm_available is False
    assert resp.notice is not None and "GROQ_API_KEY" in resp.notice
    assert len(resp.sources) == 3
    assert all(s.page_number is not None for s in resp.sources)
    assert "acme_corp_fy2025_report.txt" in resp.answer


def test_rag_with_llm_generates_cited_response(
    loaded_sample_report: LoadedDocument, fake_embeddings
) -> None:
    chunks = TextProcessor(chunk_size=900, chunk_overlap=150).chunk_document(loaded_sample_report)
    store = FinancialVectorStore(embedding_service=fake_embeddings, model_name="test-stub")
    store.build_from_documents(chunks)

    fake_llm = FakeLLMProvider(
        "Total revenue was $486.4 million in FY2025 [acme_corp_fy2025_report.txt, Page 1]."
    )
    pipeline = FinancialRAGPipeline(vector_store=store, llm_provider=fake_llm, top_k=3, min_similarity_score=0.05)
    resp = pipeline.answer("What was total revenue in FY2025?")

    assert resp.mode == "rag"
    assert resp.llm_available is True
    assert "$486.4 million" in resp.answer
    assert "acme_corp_fy2025_report.txt" in resp.answer
    assert len(resp.sources) == 3


def test_rag_no_documents_returns_clear_message(fake_embeddings) -> None:
    store = FinancialVectorStore(embedding_service=fake_embeddings, model_name="test-stub")
    pipeline = FinancialRAGPipeline(vector_store=store, llm_provider=GroqLLMProvider(api_key=""))
    resp = pipeline.answer("What is net income?")
    assert resp.mode == "no_documents"
    assert resp.sources == []


def test_rag_low_similarity_flags_insufficient_context(
    loaded_sample_report: LoadedDocument, fake_embeddings
) -> None:
    chunks = TextProcessor(chunk_size=900, chunk_overlap=150).chunk_document(loaded_sample_report)
    store = FinancialVectorStore(embedding_service=fake_embeddings, model_name="test-stub")
    store.build_from_documents(chunks)

    fake_llm = FakeLLMProvider("Should not be called.")
    pipeline = FinancialRAGPipeline(vector_store=store, llm_provider=fake_llm, min_similarity_score=0.99)
    resp = pipeline.answer("Who won the World Cup?")
    assert resp.mode == "insufficient_context"
    assert resp.sufficient_context is False
