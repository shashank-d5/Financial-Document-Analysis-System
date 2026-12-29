"""FinBERT financial sentiment analysis view with distributions, highlights, and doc comparison."""

from __future__ import annotations

import html
from typing import Callable

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from models.financial_schemas import (
    DocumentRecord,
    DocumentSentimentSummary,
    DocumentStatus,
    PassageSentiment,
)
from ui.components import render_kpi_card, render_page_header, sentiment_badge_html


def render_sentiment_view(
    registry: dict[str, DocumentRecord],
    sentiment_summaries: dict[str, DocumentSentimentSummary],
    on_run_sentiment: Callable[[list[str]], dict[str, DocumentSentimentSummary]],
    on_analyze_custom_text: Callable[[str], PassageSentiment],
) -> None:
    """Render the FinBERT sentiment dashboard page."""
    render_page_header(
        "Financial Sentiment Analysis (FinBERT)",
        "Passage-level sentiment classification using ProsusAI/finbert with aggregated distributions and key highlights.",
    )

    processed_docs = [d for d in registry.values() if d.status == DocumentStatus.PROCESSED]

    # Interactive quick single-passage analyzer
    with st.expander("Analyze a Custom Financial Statement", expanded=not bool(processed_docs)):
        sample_text = st.text_area(
            "Enter a financial sentence or excerpt:",
            placeholder="e.g., Revenue rose 18% year-over-year, driven by strong cloud subscription demand and expanding operating margins.",
            height=90,
        )
        if st.button("Analyze Passage Sentiment"):
            if not sample_text.strip():
                st.warning("Please enter some text to analyze.")
            else:
                with st.spinner("Running FinBERT inference..."):
                    pred = on_analyze_custom_text(sample_text.strip())
                st.markdown(sentiment_badge_html(pred.label, pred.confidence), unsafe_allow_html=True)
                score_df = pd.DataFrame(
                    [{"Sentiment": k.capitalize(), "Probability": v} for k, v in pred.scores.items()]
                )
                st.dataframe(score_df, use_container_width=True, hide_index=True)

    if not processed_docs:
        st.info("Upload documents in **Document Management** to run document-level FinBERT sentiment analysis.")
        return

    c1, c2 = st.columns([2.5, 1.2])
    with c1:
        doc_map = {d.document_name: d.doc_id for d in processed_docs}
        selected_names = st.multiselect(
            "Documents to Analyze",
            options=list(doc_map.keys()),
            default=list(doc_map.keys()),
        )
    with c2:
        st.markdown("<div style='height: 1.7rem;'></div>", unsafe_allow_html=True)
        run_clicked = st.button("Run FinBERT Analysis", type="primary", use_container_width=True)

    if run_clicked:
        if not selected_names:
            st.warning("Select at least one document.")
        else:
            target_ids = [doc_map[name] for name in selected_names]
            with st.spinner("Analyzing document passages with ProsusAI/finbert (CPU batched inference)..."):
                on_run_sentiment(target_ids)
            st.success("FinBERT sentiment analysis complete.")

    active_summaries = {
        doc_id: s for doc_id, s in sentiment_summaries.items() if doc_id in registry
    }
    if not active_summaries:
        st.info("Click **Run FinBERT Analysis** to analyze passages across your uploaded documents.")
        return

    # Aggregate across all analyzed docs
    total_pos = sum(s.positive_count for s in active_summaries.values())
    total_neg = sum(s.negative_count for s in active_summaries.values())
    total_neu = sum(s.neutral_count for s in active_summaries.values())
    total_all = total_pos + total_neg + total_neu
    weighted_conf = (
        sum(s.avg_confidence * s.total_passages for s in active_summaries.values()) / total_all
        if total_all
        else 0.0
    )
    net_score = (total_pos - total_neg) / total_all if total_all else 0.0

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Positive Passages", f"{total_pos}", f"{(total_pos / total_all * 100):.1f}% of corpus" if total_all else "0%")
    with k2:
        render_kpi_card("Neutral Passages", f"{total_neu}", f"{(total_neu / total_all * 100):.1f}% of corpus" if total_all else "0%")
    with k3:
        render_kpi_card("Negative Passages", f"{total_neg}", f"{(total_neg / total_all * 100):.1f}% of corpus" if total_all else "0%")
    with k4:
        render_kpi_card("Net Sentiment Score", f"{net_score:+.2f}", f"Avg confidence: {weighted_conf * 100:.1f}%")

    # Charts
    chart_left, chart_right = st.columns(2)
    with chart_left:
        st.markdown('<div class="fi-section-title">Overall Sentiment Distribution</div>', unsafe_allow_html=True)
        pie_fig = go.Figure(
            data=[
                go.Pie(
                    labels=["Positive", "Neutral", "Negative"],
                    values=[total_pos, total_neu, total_neg],
                    hole=0.5,
                    marker_colors=["#10b981", "#64748b", "#ef4444"],
                )
            ]
        )
        pie_fig.update_layout(height=320, margin=dict(t=20, b=20, l=20, r=20), paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(pie_fig, use_container_width=True)

    with chart_right:
        st.markdown('<div class="fi-section-title">Document-Level Sentiment Comparison</div>', unsafe_allow_html=True)
        comp_rows = []
        for s in active_summaries.values():
            comp_rows.append({"Document": s.document_name, "Sentiment": "Positive", "Proportion (%)": s.positive_ratio * 100})
            comp_rows.append({"Document": s.document_name, "Sentiment": "Neutral", "Proportion (%)": s.neutral_ratio * 100})
            comp_rows.append({"Document": s.document_name, "Sentiment": "Negative", "Proportion (%)": s.negative_ratio * 100})
        comp_df = pd.DataFrame(comp_rows)
        bar_fig = px.bar(
            comp_df,
            x="Document",
            y="Proportion (%)",
            color="Sentiment",
            barmode="stack",
            color_discrete_map={"Positive": "#10b981", "Neutral": "#64748b", "Negative": "#ef4444"},
        )
        bar_fig.update_layout(height=320, margin=dict(t=20, b=20, l=20, r=20), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(bar_fig, use_container_width=True)

    # Top strongly positive and negative passages
    all_passages = [p for s in active_summaries.values() for p in s.passages]
    top_pos = sorted([p for p in all_passages if p.label.value == "positive"], key=lambda x: x.confidence, reverse=True)[:5]
    top_neg = sorted([p for p in all_passages if p.label.value == "negative"], key=lambda x: x.confidence, reverse=True)[:5]

    p_left, p_right = st.columns(2)
    with p_left:
        st.markdown('<div class="fi-section-title">Strongly Positive Passages</div>', unsafe_allow_html=True)
        if not top_pos:
            st.caption("No positive passages identified.")
        for p in top_pos:
            page_str = f"Page {p.page_number}" if p.page_number else "Page N/A"
            st.markdown(
                f"""
                <div class="fi-passage fi-passage-pos">
                    <div class="fi-passage-meta">{html.escape(p.document_name)} • {page_str} • Confidence: {p.confidence * 100:.1f}%</div>
                    <div>{html.escape(p.text)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with p_right:
        st.markdown('<div class="fi-section-title">Strongly Negative Passages</div>', unsafe_allow_html=True)
        if not top_neg:
            st.caption("No negative passages identified.")
        for p in top_neg:
            page_str = f"Page {p.page_number}" if p.page_number else "Page N/A"
            st.markdown(
                f"""
                <div class="fi-passage fi-passage-neg">
                    <div class="fi-passage-meta">{html.escape(p.document_name)} • {page_str} • Confidence: {p.confidence * 100:.1f}%</div>
                    <div>{html.escape(p.text)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with st.expander("View All Analyzed Passages", expanded=False):
        table_rows = [
            {
                "Document": p.document_name,
                "Page": p.page_number,
                "Label": p.label.value.capitalize(),
                "Confidence (%)": round(p.confidence * 100, 1),
                "Passage": p.text,
            }
            for p in all_passages
        ]
        st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)
