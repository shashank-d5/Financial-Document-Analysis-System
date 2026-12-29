"""Financial Intelligence | AI-Powered Document Analysis System (Streamlit App)."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from config.settings import Settings, get_settings
from core.document_loader import DocumentLoader
from core.embeddings import EmbeddingModelError, SentenceTransformerEmbeddingService
from core.financial_extractor import FinancialInformationExtractor
from core.llm_provider import BaseLLMProvider, create_llm_provider
from core.rag_pipeline import FinancialRAGPipeline
from core.sentiment_analyzer import FinBERTSentimentAnalyzer, SentimentModelError
from core.text_processor import TextProcessor
from core.vector_store import FinancialVectorStore
from models.financial_schemas import (
    DocumentRecord,
    DocumentSentimentSummary,
    DocumentStatus,
    FinancialExtractionResult,
    PassageSentiment,
    RAGResponse,
)
from ui.chat_interface import render_chat_interface
from ui.dashboard import render_dashboard
from ui.document_manager import render_document_manager
from ui.insights_view import render_insights_view
from ui.sentiment_view import render_sentiment_view
from ui.styles import CUSTOM_CSS
from utils.file_utils import load_registry, remove_file_safely, save_registry
from utils.logger import get_logger

st.set_page_config(
    page_title="Financial Intelligence | AI Document Analysis",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def load_app_settings() -> Settings:
    """Load and cache environment configuration."""
    return get_settings()


@st.cache_resource(show_spinner=False)
def load_embedding_service(model_name: str, device: str) -> SentenceTransformerEmbeddingService:
    """Cache the Sentence-Transformer embedding service across Streamlit reruns."""
    return SentenceTransformerEmbeddingService(model_name=model_name, device=device)


@st.cache_resource(show_spinner=False)
def load_sentiment_analyzer(
    model_name: str, device: str, batch_size: int, max_length: int
) -> FinBERTSentimentAnalyzer:
    """Cache the FinBERT sentiment analyzer across Streamlit reruns."""
    return FinBERTSentimentAnalyzer(
        model_name=model_name, device=device, batch_size=batch_size, max_length=max_length
    )


def _init_session_state(settings: Settings, embedding_service: SentenceTransformerEmbeddingService) -> None:
    """Initialize persistent session objects once per session."""
    if "initialized" in st.session_state:
        return

    st.session_state["chunk_size"] = settings.chunk_size
    st.session_state["chunk_overlap"] = settings.chunk_overlap
    st.session_state["registry"] = load_registry(settings.registry_path)
    st.session_state["sentiment_summaries"] = {}
    st.session_state["extraction_result"] = None
    st.session_state["chat_history"] = []

    vector_store = FinancialVectorStore(
        embedding_service=embedding_service,
        model_name=settings.embedding_model,
    )
    loaded = vector_store.load(settings.index_dir)

    # Guard against stale index entries referencing deleted documents
    active_ids = {
        doc_id for doc_id, rec in st.session_state["registry"].items() if rec.status == DocumentStatus.PROCESSED
    }
    indexed_ids = vector_store.get_indexed_doc_ids()
    if loaded and not indexed_ids.issubset(active_ids):
        _rebuild_index_internal(settings, vector_store, st.session_state["registry"], settings.chunk_size, settings.chunk_overlap)

    st.session_state["vector_store"] = vector_store
    st.session_state["initialized"] = True


def _rebuild_index_internal(
    settings: Settings,
    vector_store: FinancialVectorStore,
    registry: dict[str, DocumentRecord],
    chunk_size: int,
    chunk_overlap: int,
) -> int:
    """Rebuild FAISS index cleanly from all valid stored documents in the registry."""
    loader = DocumentLoader(
        supported_extensions=settings.supported_extensions,
        max_file_size_mb=settings.max_file_size_mb,
        min_chars_per_page=settings.min_chars_per_page,
    )
    processor = TextProcessor(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    all_chunks = []

    for doc_id, rec in registry.items():
        if rec.status != DocumentStatus.PROCESSED:
            continue
        file_path = Path(rec.source_file)
        if not file_path.exists():
            rec.chunk_count = 0
            continue
        loaded = loader.load_from_path(file_path, persist_file=False)
        loaded.record.doc_id = doc_id
        loaded.record.document_name = rec.document_name
        loaded.record.source_file = rec.source_file
        doc_chunks = processor.chunk_document(loaded)
        rec.chunk_count = len(doc_chunks)
        rec.page_count = loaded.record.page_count
        rec.char_count = loaded.record.char_count
        all_chunks.extend(doc_chunks)

    total = vector_store.build_from_documents(all_chunks)
    vector_store.save(settings.index_dir)
    save_registry(registry, settings.registry_path)
    return total


def main() -> None:
    settings = load_app_settings()
    logger = get_logger("app", log_level=settings.log_level, log_file=settings.logs_dir / "app.log")
    embedding_service = load_embedding_service(settings.embedding_model, settings.device)
    _init_session_state(settings, embedding_service)

    llm_provider: BaseLLMProvider = create_llm_provider(settings)
    vector_store: FinancialVectorStore = st.session_state["vector_store"]
    registry: dict[str, DocumentRecord] = st.session_state["registry"]

    # Sidebar navigation
    with st.sidebar:
        st.markdown("## 📊 Financial AI")
        st.caption("RAG • FinBERT • Structured Insights")
        st.divider()
        page = st.radio(
            "Navigation",
            [
                "Dashboard",
                "Document Management",
                "Ask Financial AI",
                "Sentiment Analysis",
                "Financial Insights",
            ],
            label_visibility="collapsed",
        )
        st.divider()

        processed_count = sum(1 for d in registry.values() if d.status == DocumentStatus.PROCESSED)
        st.markdown(f"**Documents Indexed:** {processed_count}")
        st.markdown(f"**FAISS Chunks:** {vector_store.total_chunks}")
        llm_badge = "🟢 Connected" if llm_provider.is_available() else "🟡 Fallback Mode"
        st.markdown(f"**LLM Status:** {llm_badge}")
        st.caption(f"Embeddings: `{settings.embedding_model.split('/')[-1]}`")
        st.caption(f"Sentiment: `{settings.sentiment_model}`")

    # Callbacks wired cleanly to core modules
    def handle_upload_files(file_tuples: list[tuple[str, bytes]]) -> list[DocumentRecord]:
        loader = DocumentLoader(
            supported_extensions=settings.supported_extensions,
            max_file_size_mb=settings.max_file_size_mb,
            min_chars_per_page=settings.min_chars_per_page,
        )
        processor = TextProcessor(
            chunk_size=st.session_state["chunk_size"],
            chunk_overlap=st.session_state["chunk_overlap"],
        )
        existing_hashes = {rec.file_hash for rec in registry.values() if rec.status == DocumentStatus.PROCESSED}
        outcomes: list[DocumentRecord] = []
        new_chunks = []

        for filename, content in file_tuples:
            loaded = loader.load_from_bytes(
                filename=filename,
                file_bytes=content,
                existing_hashes=existing_hashes,
                uploads_dir=settings.uploads_dir,
                persist_file=True,
            )
            rec = loaded.record
            outcomes.append(rec)
            if rec.status == DocumentStatus.PROCESSED:
                doc_chunks = processor.chunk_document(loaded)
                rec.chunk_count = len(doc_chunks)
                new_chunks.extend(doc_chunks)
                registry[rec.doc_id] = rec
                existing_hashes.add(rec.file_hash)
            elif rec.status in {DocumentStatus.OCR_REQUIRED, DocumentStatus.EMPTY, DocumentStatus.ERROR, DocumentStatus.UNSUPPORTED}:
                # Track non-duplicate issues visibly in library without indexing
                if rec.doc_id != "invalid" and rec.doc_id not in registry:
                    registry[rec.doc_id] = rec

        if new_chunks:
            try:
                vector_store.add_documents(new_chunks)
                vector_store.save(settings.index_dir)
            except EmbeddingModelError as exc:
                st.error(str(exc))
                logger.error("Embedding failed during upload: %s", exc)
        save_registry(registry, settings.registry_path)
        return outcomes

    def handle_delete_document(doc_id: str) -> None:
        rec = registry.pop(doc_id, None)
        if rec and rec.source_file:
            remove_file_safely(Path(rec.source_file))
        st.session_state["sentiment_summaries"].pop(doc_id, None)
        st.session_state["extraction_result"] = None
        _rebuild_index_internal(
            settings,
            vector_store,
            registry,
            st.session_state["chunk_size"],
            st.session_state["chunk_overlap"],
        )

    def handle_rebuild_index() -> int:
        st.session_state["extraction_result"] = None
        return _rebuild_index_internal(
            settings,
            vector_store,
            registry,
            st.session_state["chunk_size"],
            st.session_state["chunk_overlap"],
        )

    def handle_ask_question(question: str, top_k: int, doc_ids: set[str] | None) -> RAGResponse:
        pipeline = FinancialRAGPipeline(
            vector_store=vector_store,
            llm_provider=llm_provider,
            top_k=top_k,
            min_similarity_score=settings.min_similarity_score,
        )
        return pipeline.answer(question=question, top_k=top_k, doc_ids=doc_ids)

    def handle_run_sentiment(doc_ids: list[str]) -> dict[str, DocumentSentimentSummary]:
        analyzer = load_sentiment_analyzer(
            settings.sentiment_model,
            settings.device,
            settings.sentiment_batch_size,
            settings.sentiment_max_length,
        )
        loader = DocumentLoader(
            supported_extensions=settings.supported_extensions,
            max_file_size_mb=settings.max_file_size_mb,
            min_chars_per_page=settings.min_chars_per_page,
        )
        results: dict[str, DocumentSentimentSummary] = {}
        try:
            for doc_id in doc_ids:
                rec = registry.get(doc_id)
                if not rec or rec.status != DocumentStatus.PROCESSED:
                    continue
                loaded = loader.load_from_path(Path(rec.source_file), persist_file=False)
                loaded.record.doc_id = rec.doc_id
                loaded.record.document_name = rec.document_name
                summary = analyzer.analyze_document(loaded)
                st.session_state["sentiment_summaries"][doc_id] = summary
                results[doc_id] = summary
        except SentimentModelError as exc:
            st.error(str(exc))
            logger.error("FinBERT analysis failed: %s", exc)
        return results

    def handle_custom_sentiment(text: str) -> PassageSentiment:
        analyzer = load_sentiment_analyzer(
            settings.sentiment_model,
            settings.device,
            settings.sentiment_batch_size,
            settings.sentiment_max_length,
        )
        return analyzer.analyze_texts([text])[0]

    def handle_run_extraction(doc_ids: set[str] | None) -> FinancialExtractionResult:
        extractor = FinancialInformationExtractor(
            vector_store=vector_store,
            llm_provider=llm_provider,
        )
        result = extractor.extract(doc_ids=doc_ids)
        st.session_state["extraction_result"] = result
        return result

    # Page router
    sample_path = settings.sample_data_dir / "acme_corp_fy2025_report.txt"
    if page == "Dashboard":
        render_dashboard(
            registry=registry,
            total_chunks=vector_store.total_chunks,
            index_ready=vector_store.is_ready,
            llm_available=llm_provider.is_available(),
            llm_status_message=llm_provider.status_message(),
            sentiment_summaries=st.session_state["sentiment_summaries"],
            embedding_model=settings.embedding_model,
            sentiment_model=settings.sentiment_model,
        )
    elif page == "Document Management":
        new_size, new_overlap = render_document_manager(
            registry=registry,
            sample_file_path=sample_path,
            on_upload_files=handle_upload_files,
            on_delete_document=handle_delete_document,
            on_rebuild_index=handle_rebuild_index,
            chunk_size=st.session_state["chunk_size"],
            chunk_overlap=st.session_state["chunk_overlap"],
        )
        st.session_state["chunk_size"] = new_size
        st.session_state["chunk_overlap"] = new_overlap
    elif page == "Ask Financial AI":
        render_chat_interface(
            registry=registry,
            index_ready=vector_store.is_ready,
            llm_available=llm_provider.is_available(),
            llm_status_message=llm_provider.status_message(),
            default_top_k=settings.top_k,
            on_ask_question=handle_ask_question,
        )
    elif page == "Sentiment Analysis":
        render_sentiment_view(
            registry=registry,
            sentiment_summaries=st.session_state["sentiment_summaries"],
            on_run_sentiment=handle_run_sentiment,
            on_analyze_custom_text=handle_custom_sentiment,
        )
    elif page == "Financial Insights":
        render_insights_view(
            registry=registry,
            index_ready=vector_store.is_ready,
            llm_available=llm_provider.is_available(),
            llm_status_message=llm_provider.status_message(),
            extraction_result=st.session_state["extraction_result"],
            on_run_extraction=handle_run_extraction,
        )


if __name__ == "__main__":
    main()
