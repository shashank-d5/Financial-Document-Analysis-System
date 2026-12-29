"""Dashboard overview view displaying corpus metrics, index health, and sentiment snapshot."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from models.financial_schemas import DocumentRecord, DocumentSentimentSummary, DocumentStatus
from ui.components import render_kpi_card, render_llm_status_banner, render_page_header, sentiment_badge_html


def render_dashboard(
    registry: dict[str, DocumentRecord],
    total_chunks: int,
    index_ready: bool,
    llm_available: bool,
    llm_status_message: str,
    sentiment_summaries: dict[str, DocumentSentimentSummary],
    embedding_model: str,
    sentiment_model: str,
) -> None:
    """Render the main executive dashboard page."""
    render_page_header(
        "Financial Intelligence | AI-Powered Document Analysis",
        "Semantic RAG question answering, FinBERT financial sentiment analysis, and structured metric extraction.",
    )

    render_llm_status_banner(llm_available, llm_status_message)

    processed_docs = [d for d in registry.values() if d.status == DocumentStatus.PROCESSED]
    total_pages = sum(d.page_count for d in processed_docs)
    total_docs = len(processed_docs)
    status_label = "Ready" if index_ready else "Empty"
    status_sub = f"{total_chunks} vector(s) in FAISS" if index_ready else "Upload documents to build index"

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        render_kpi_card("Uploaded Documents", str(total_docs), f"{len(registry)} total tracked")
    with col2:
        render_kpi_card("Processed Pages", str(total_pages), "Across indexed files")
    with col3:
        render_kpi_card("Indexed Chunks", str(total_chunks), f"Model: {embedding_model.split('/')[-1]}")
    with col4:
        render_kpi_card("Vector Index Status", status_label, status_sub)

    st.markdown('<div class="fi-section-title">System Overview & Sentiment Snapshot</div>', unsafe_allow_html=True)
    left, right = st.columns([1.2, 1.0])

    with left:
        if not processed_docs:
            st.warning(
                "No financial documents are indexed yet. Go to **Document Management** to upload "
                "a PDF, DOCX, or TXT report — or load the included synthetic sample report in one click."
            )
        else:
            st.markdown("**Indexed Document Library**")
            rows = [
                {
                    "Document": d.document_name,
                    "Type": d.file_extension.upper().lstrip("."),
                    "Pages": d.page_count,
                    "Chunks": d.chunk_count,
                    "Characters": f"{d.char_count:,}",
                }
                for d in processed_docs
            ]
            st.dataframe(rows, use_container_width=True, hide_index=True)

        st.markdown("**Active Pipeline Configuration**")
        st.markdown(
            f"- **Embeddings:** `{embedding_model}` (CPU, cosine similarity via FAISS `IndexFlatIP`)\n"
            f"- **Sentiment Model:** `{sentiment_model}` (batched passage-level aggregation)\n"
            f"- **LLM Status:** `{llm_status_message}`\n"
            f"- **Supported Formats:** PDF (PyMuPDF + scanned detection), DOCX, TXT"
        )

    with right:
        if sentiment_summaries:
            pos = sum(s.positive_count for s in sentiment_summaries.values())
            neg = sum(s.negative_count for s in sentiment_summaries.values())
            neu = sum(s.neutral_count for s in sentiment_summaries.values())
            total = pos + neg + neu
            net = (pos - neg) / total if total else 0.0
            overall = "positive" if net > 0.10 else ("negative" if net < -0.10 else "neutral")

            st.markdown(
                f"**Overall Corpus Sentiment** &nbsp; {sentiment_badge_html(overall)}",
                unsafe_allow_html=True,
            )
            fig = go.Figure(
                data=[
                    go.Pie(
                        labels=["Positive", "Neutral", "Negative"],
                        values=[pos, neu, neg],
                        hole=0.55,
                        marker_colors=["#10b981", "#64748b", "#ef4444"],
                        textinfo="percent+label",
                    )
                ]
            )
            fig.update_layout(
                margin=dict(t=15, b=10, l=10, r=10),
                height=260,
                showlegend=False,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig, use_container_width=True)
            st.caption(f"Based on {total} analyzed passage(s) across {len(sentiment_summaries)} document(s) (net score: {net:+.2f}).")
        else:
            st.info(
                "Sentiment analysis has not been run yet. Open **Sentiment Analysis** to run "
                "FinBERT across your uploaded financial documents."
            )
