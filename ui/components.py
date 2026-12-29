"""Reusable Streamlit UI components for cards, badges, and source citations."""

from __future__ import annotations

import html

import streamlit as st

from models.financial_schemas import DocumentStatus, RetrievalResult, SentimentLabel


def render_page_header(title: str, subtitle: str) -> None:
    """Render a consistent top banner across pages."""
    safe_title = html.escape(title)
    safe_subtitle = html.escape(subtitle)
    st.markdown(
        f"""
        <div class="fi-header">
            <h1>{safe_title}</h1>
            <p>{safe_subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, subtitle: str = "") -> None:
    """Render a clean KPI metric card compatible with dark and light themes."""
    sub_html = f'<div class="fi-card-sub">{html.escape(subtitle)}</div>' if subtitle else ""
    st.markdown(
        f"""
        <div class="fi-card">
            <div class="fi-card-label">{html.escape(label)}</div>
            <div class="fi-card-value">{html.escape(value)}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def status_badge_html(status: DocumentStatus | str) -> str:
    """Return HTML badge string for a document status."""
    val = status.value if isinstance(status, DocumentStatus) else str(status)
    mapping = {
        "processed": ("Indexed", "fi-badge-green"),
        "ocr_required": ("OCR Required", "fi-badge-amber"),
        "duplicate": ("Duplicate", "fi-badge-blue"),
        "empty": ("Empty", "fi-badge-amber"),
        "unsupported": ("Unsupported", "fi-badge-red"),
        "error": ("Error", "fi-badge-red"),
    }
    label, cls = mapping.get(val, (val.title(), "fi-badge-neutral"))
    return f'<span class="fi-badge {cls}">{html.escape(label)}</span>'


def sentiment_badge_html(label: SentimentLabel | str, confidence: float | None = None) -> str:
    """Return HTML badge string for a FinBERT sentiment label."""
    val = label.value if isinstance(label, SentimentLabel) else str(label).lower()
    cls_map = {
        "positive": "fi-badge-green",
        "negative": "fi-badge-red",
        "neutral": "fi-badge-neutral",
    }
    cls = cls_map.get(val, "fi-badge-neutral")
    text = val.capitalize()
    if confidence is not None:
        text = f"{text} ({confidence * 100:.1f}%)"
    return f'<span class="fi-badge {cls}">{html.escape(text)}</span>'


def render_sources_expander(sources: list[RetrievalResult], expanded: bool = False) -> None:
    """Render retrieved chunks and similarity scores in a clean collapsible block."""
    if not sources:
        return
    with st.expander(f"Source References ({len(sources)} passage(s))", expanded=expanded):
        for idx, hit in enumerate(sources, start=1):
            meta_line = (
                f"[{idx}] {hit.citation}  •  Chunk: {hit.chunk_id}  •  "
                f"Similarity: {hit.score:.3f}"
            )
            st.markdown(
                f"""
                <div class="fi-passage fi-passage-neu">
                    <div class="fi-passage-meta">{html.escape(meta_line)}</div>
                    <div>{html.escape(hit.content)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_llm_status_banner(llm_available: bool, status_message: str) -> None:
    """Render a subtle status note indicating LLM connectivity or fallback mode."""
    if llm_available:
        st.success(f"LLM Active — {status_message}", icon="✅")
    else:
        st.info(
            f"Semantic Retrieval Mode — {status_message} "
            "Document ingestion, FAISS search, and FinBERT sentiment analysis remain fully active.",
            icon="ℹ️",
        )
