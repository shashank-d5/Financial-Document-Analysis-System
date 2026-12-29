"""Conversational RAG Q&A interface with citations, source excerpts, and fallback mode."""

from __future__ import annotations

from typing import Callable

import streamlit as st

from models.financial_schemas import DocumentRecord, DocumentStatus, RAGResponse
from ui.components import render_llm_status_banner, render_page_header, render_sources_expander

SAMPLE_QUESTIONS = [
    "What was the company's total revenue during the reporting period?",
    "What were the main factors affecting profitability?",
    "What risks did management identify?",
    "Summarize the company's cash flow position.",
    "What is management's outlook for the next fiscal year?",
]


def render_chat_interface(
    registry: dict[str, DocumentRecord],
    index_ready: bool,
    llm_available: bool,
    llm_status_message: str,
    default_top_k: int,
    on_ask_question: Callable[[str, int, set[str] | None], RAGResponse],
) -> None:
    """Render the interactive financial question-answering chat interface."""
    render_page_header(
        "Ask Financial AI",
        "Ask natural-language questions grounded strictly in your uploaded financial documents with page-level citations.",
    )
    render_llm_status_banner(llm_available, llm_status_message)

    processed_docs = [d for d in registry.values() if d.status == DocumentStatus.PROCESSED]

    # Controls bar
    c1, c2, c3 = st.columns([2.2, 1.0, 0.9])
    with c1:
        doc_options = {d.document_name: d.doc_id for d in processed_docs}
        selected_names = st.multiselect(
            "Filter Documents (leave empty to search all)",
            options=list(doc_options.keys()),
            default=[],
        )
        selected_doc_ids = {doc_options[name] for name in selected_names} if selected_names else None
    with c2:
        top_k = st.slider("Top-K Chunks", min_value=1, max_value=10, value=int(default_top_k))
    with c3:
        st.markdown("<div style='height: 1.75rem;'></div>", unsafe_allow_html=True)
        if st.button("Clear Chat", use_container_width=True):
            st.session_state["chat_history"] = []
            st.rerun()

    if not index_ready or not processed_docs:
        st.warning("Upload and index at least one document in **Document Management** to start asking questions.")
        return

    # Quick suggestion chips
    st.caption("Quick example questions:")
    chip_cols = st.columns(len(SAMPLE_QUESTIONS))
    queued_prompt: str | None = None
    for idx, q in enumerate(SAMPLE_QUESTIONS):
        with chip_cols[idx]:
            short_label = q[:34] + "..." if len(q) > 37 else q
            if st.button(short_label, key=f"sample_q_{idx}", help=q, use_container_width=True):
                queued_prompt = q

    st.session_state.setdefault("chat_history", [])

    # Render history
    for entry in st.session_state["chat_history"]:
        with st.chat_message("user"):
            st.markdown(entry["question"])
        with st.chat_message("assistant"):
            if entry.get("notice"):
                st.info(entry["notice"])
            if entry.get("mode") == "insufficient_context":
                st.warning("Insufficient context in uploaded documents to answer confidently.")
            st.markdown(entry["answer"])
            if entry.get("model_used"):
                st.caption(f"Answered by: `{entry['model_used']}`")
            elif entry.get("mode") == "semantic_fallback":
                st.caption("Mode: Semantic Retrieval Fallback (no LLM API call)")
            render_sources_expander(entry.get("sources", []), expanded=False)

    # Chat input
    user_input = st.chat_input("Ask a question about revenue, risks, cash flow, margins, or outlook...")
    question = queued_prompt or user_input

    if question:
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Retrieving relevant passages and preparing answer..."):
                response = on_ask_question(question, int(top_k), selected_doc_ids)

            if response.notice:
                st.info(response.notice)
            if response.mode == "insufficient_context":
                st.warning("Insufficient context in uploaded documents to answer confidently.")
            st.markdown(response.answer)
            if response.model_used:
                st.caption(f"Answered by: `{response.model_used}`")
            elif response.mode == "semantic_fallback":
                st.caption("Mode: Semantic Retrieval Fallback (no LLM API call)")
            render_sources_expander(response.sources, expanded=True)

        st.session_state["chat_history"].append(
            {
                "question": response.question,
                "answer": response.answer,
                "sources": response.sources,
                "mode": response.mode,
                "notice": response.notice,
                "model_used": response.model_used,
            }
        )
