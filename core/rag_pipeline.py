"""End-to-end LangChain Retrieval-Augmented Generation (RAG) pipeline."""

from __future__ import annotations

import re

from langchain_core.output_parsers import StrOutputParser

from core.llm_provider import BaseLLMProvider, LLMUnavailableError
from core.vector_store import FinancialVectorStore
from models.financial_schemas import RAGResponse, RetrievalResult
from prompts.rag_prompt import build_rag_prompt
from utils.helpers import format_context_for_llm, truncate_text
from utils.logger import get_logger

logger = get_logger(__name__)


def preprocess_query(query: str) -> str:
    """Normalize whitespace and strip stray formatting from a user query."""
    cleaned = re.sub(r"\s+", " ", (query or "").strip())
    return cleaned


class FinancialRAGPipeline:
    """Orchestrates retrieval, grounding, citations, and graceful LLM fallback."""

    def __init__(
        self,
        vector_store: FinancialVectorStore,
        llm_provider: BaseLLMProvider,
        top_k: int = 4,
        min_similarity_score: float = 0.15,
    ) -> None:
        self.vector_store = vector_store
        self.llm_provider = llm_provider
        self.top_k = top_k
        self.min_similarity_score = min_similarity_score
        self.prompt = build_rag_prompt()

    def retrieve(
        self,
        question: str,
        top_k: int | None = None,
        doc_ids: set[str] | None = None,
    ) -> list[RetrievalResult]:
        """Run semantic retrieval against the FAISS index."""
        cleaned = preprocess_query(question)
        if not cleaned or not self.vector_store.is_ready:
            return []
        k = top_k if top_k is not None else self.top_k
        return self.vector_store.search(query=cleaned, top_k=k, doc_ids=doc_ids)

    def answer(
        self,
        question: str,
        top_k: int | None = None,
        doc_ids: set[str] | None = None,
    ) -> RAGResponse:
        """Answer a natural-language financial question with strict source attribution."""
        cleaned_question = preprocess_query(question)
        if not cleaned_question:
            return RAGResponse(
                question=question,
                answer="Please enter a financial question about your uploaded documents.",
                sources=[],
                mode="empty_query",
                llm_available=self.llm_provider.is_available(),
                sufficient_context=False,
            )

        if not self.vector_store.is_ready:
            return RAGResponse(
                question=cleaned_question,
                answer=(
                    "No indexed documents are available yet. Please upload at least one "
                    "financial document (PDF, DOCX, or TXT) in Document Management first."
                ),
                sources=[],
                mode="no_documents",
                llm_available=self.llm_provider.is_available(),
                sufficient_context=False,
            )

        results = self.retrieve(cleaned_question, top_k=top_k, doc_ids=doc_ids)
        if not results:
            return RAGResponse(
                question=cleaned_question,
                answer="No relevant passages were found in the currently selected documents.",
                sources=[],
                mode="insufficient_context",
                llm_available=self.llm_provider.is_available(),
                sufficient_context=False,
            )

        top_score = max(r.score for r in results)
        sufficient = top_score >= self.min_similarity_score

        # If no LLM credentials are configured, return semantic retrieval fallback
        if not self.llm_provider.is_available():
            return self._build_semantic_fallback(cleaned_question, results, sufficient=sufficient)

        # If question is clearly unrelated to uploaded documents, avoid hallucinating
        if not sufficient:
            return RAGResponse(
                question=cleaned_question,
                answer=(
                    "The uploaded documents do not appear to contain sufficient relevant information "
                    f"to answer this question (highest semantic similarity: {top_score:.2f}, "
                    f"threshold: {self.min_similarity_score:.2f}). Try rephrasing your question or "
                    "uploading a document covering this topic."
                ),
                sources=results,
                mode="insufficient_context",
                llm_available=True,
                model_used=self.llm_provider.model_name,
                sufficient_context=False,
            )

        context = format_context_for_llm(results)
        try:
            chat_model = self.llm_provider.get_chat_model()
            chain = self.prompt | chat_model | StrOutputParser()
            generated = chain.invoke({"context": context, "question": cleaned_question}).strip()

            return RAGResponse(
                question=cleaned_question,
                answer=generated,
                sources=results,
                mode="rag",
                llm_available=True,
                model_used=f"{self.llm_provider.provider_name} / {self.llm_provider.model_name}",
                sufficient_context=True,
            )
        except LLMUnavailableError as exc:
            logger.warning("LLM unavailable during generation: %s", exc)
            return self._build_semantic_fallback(
                cleaned_question, results, sufficient=sufficient, custom_notice=str(exc)
            )
        except Exception as exc:
            logger.exception("LLM generation failed; returning semantic fallback.")
            return self._build_semantic_fallback(
                cleaned_question,
                results,
                sufficient=sufficient,
                custom_notice=f"LLM request failed ({exc}). Showing semantic retrieval results instead.",
            )

    def _build_semantic_fallback(
        self,
        question: str,
        results: list[RetrievalResult],
        sufficient: bool,
        custom_notice: str | None = None,
    ) -> RAGResponse:
        """Construct a transparent, cited semantic-search-only response when LLM is unavailable."""
        notice = custom_notice or (
            "Generative QA is unavailable because no LLM API key is configured. "
            "Showing the most relevant document passages via semantic retrieval (FAISS + MiniLM). "
            "Set GROQ_API_KEY (or OPENAI_API_KEY) in your .env file to enable synthesized LLM answers."
        )

        if not sufficient:
            body = (
                "The uploaded documents do not appear to strongly match this question "
                f"(top similarity: {results[0].score:.2f}). Here are the closest excerpts found:\n\n"
            )
        else:
            body = "Most relevant passages retrieved for your question:\n\n"

        lines = [body]
        for idx, hit in enumerate(results, start=1):
            lines.append(
                f"{idx}. **[{hit.citation}]** *(similarity: {hit.score:.3f})*\n"
                f"   > {truncate_text(hit.content, max_chars=950)}"
            )

        return RAGResponse(
            question=question,
            answer="\n\n".join(lines),
            sources=results,
            mode="semantic_fallback",
            llm_available=False,
            model_used=None,
            notice=notice,
            sufficient_context=sufficient,
        )
