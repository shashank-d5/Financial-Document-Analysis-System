"""Structured financial information extraction view with JSON/CSV export."""

from __future__ import annotations

import json
from typing import Callable

import pandas as pd
import streamlit as st

from models.financial_schemas import (
    DocumentRecord,
    DocumentStatus,
    FinancialExtractionResult,
    InsightItem,
)
from ui.components import render_kpi_card, render_llm_status_banner, render_page_header
from utils.helpers import extraction_to_flat_rows


def render_insights_view(
    registry: dict[str, DocumentRecord],
    index_ready: bool,
    llm_available: bool,
    llm_status_message: str,
    extraction_result: FinancialExtractionResult | None,
    on_run_extraction: Callable[[set[str] | None], FinancialExtractionResult],
) -> None:
    """Render structured financial metrics, risks, outlook, and export controls."""
    render_page_header(
        "Financial Insights & Structured Extraction",
        "Extract validated company metadata, core financial metrics, risks, and management outlook as strict Pydantic JSON.",
    )
    render_llm_status_banner(llm_available, llm_status_message)

    processed_docs = [d for d in registry.values() if d.status == DocumentStatus.PROCESSED]
    if not index_ready or not processed_docs:
        st.warning("Upload and index at least one document in **Document Management** first.")
        return

    c1, c2 = st.columns([2.5, 1.2])
    with c1:
        doc_map = {d.document_name: d.doc_id for d in processed_docs}
        selected_names = st.multiselect(
            "Filter Documents for Extraction (leave empty for all)",
            options=list(doc_map.keys()),
            default=[],
        )
        selected_ids = {doc_map[n] for n in selected_names} if selected_names else None
    with c2:
        st.markdown("<div style='height: 1.7rem;'></div>", unsafe_allow_html=True)
        run_clicked = st.button("Extract Financial Insights", type="primary", use_container_width=True)

    if run_clicked:
        with st.spinner("Extracting schema-constrained financial information..."):
            extraction_result = on_run_extraction(selected_ids)
        if extraction_result.status == "success":
            st.success("Structured financial extraction complete.")
        elif extraction_result.status == "llm_unavailable":
            st.info(extraction_result.extraction_notes)
        else:
            st.error(extraction_result.extraction_notes)

    if extraction_result is None:
        st.info(
            "Click **Extract Financial Insights** to pull structured metrics and qualitative insights. "
            "Missing fields are strictly returned as `null` rather than estimated or assumed."
        )
        return

    if extraction_result.status != "success":
        if extraction_result.extraction_notes:
            st.warning(extraction_result.extraction_notes)
        return

    # Company info bar
    info = extraction_result.company_info
    st.markdown('<div class="fi-section-title">Company Information</div>', unsafe_allow_html=True)
    ci1, ci2, ci3, ci4 = st.columns(4)
    with ci1:
        render_kpi_card("Company", info.company_name or "Not reported")
    with ci2:
        render_kpi_card("Reporting Period", info.reporting_period or "Not reported")
    with ci3:
        render_kpi_card("Financial Year", info.financial_year or "Not reported")
    with ci4:
        render_kpi_card("Currency", info.currency or "Not reported")

    # Core financial metrics grid
    st.markdown('<div class="fi-section-title">Key Financial Metrics</div>', unsafe_allow_html=True)
    metric_specs = [
        ("Revenue", extraction_result.metrics.revenue),
        ("Net Income", extraction_result.metrics.net_income),
        ("Operating Income", extraction_result.metrics.operating_income),
        ("Cash Flow", extraction_result.metrics.cash_flow),
        ("Total Assets", extraction_result.metrics.total_assets),
        ("Total Liabilities", extraction_result.metrics.total_liabilities),
        ("EPS", extraction_result.metrics.eps),
        ("Profit Margin", extraction_result.metrics.profit_margin),
    ]

    for row_start in (0, 4):
        cols = st.columns(4)
        for col, (label, metric) in zip(cols, metric_specs[row_start : row_start + 4]):
            with col:
                display = metric.display_value or (
                    f"{metric.value:,.2f}" if metric.value is not None else "Unavailable (null)"
                )
                sub_parts = []
                if metric.is_estimate:
                    sub_parts.append("Estimate/Guidance")
                if metric.reporting_period:
                    sub_parts.append(metric.reporting_period)
                if metric.source_page is not None:
                    sub_parts.append(f"p.{metric.source_page}")
                render_kpi_card(label, display, " • ".join(sub_parts))

    # Qualitative sections
    col_a, col_b = st.columns(2)
    with col_a:
        _render_insight_list("Key Financial Developments", extraction_result.key_developments)
        _render_insight_list("Positive Highlights", extraction_result.positive_highlights)
        _render_insight_list("Management Outlook", extraction_result.management_outlook)
    with col_b:
        _render_insight_list("Identified Risks", extraction_result.identified_risks)
        _render_insight_list("Negative Highlights", extraction_result.negative_highlights)

    if extraction_result.extraction_notes:
        st.caption(f"Notes: {extraction_result.extraction_notes}")
    if extraction_result.model_used:
        st.caption(f"Extracted with: `{extraction_result.model_used}`")

    # Export controls
    st.markdown('<div class="fi-section-title">Export Structured Results</div>', unsafe_allow_html=True)
    e1, e2 = st.columns(2)
    json_payload = json.dumps(extraction_result.model_dump(mode="json"), indent=2)
    csv_df = pd.DataFrame(extraction_to_flat_rows(extraction_result))
    csv_payload = csv_df.to_csv(index=False).encode("utf-8")

    with e1:
        st.download_button(
            "Download JSON",
            data=json_payload,
            file_name="financial_insights.json",
            mime="application/json",
            use_container_width=True,
        )
    with e2:
        st.download_button(
            "Download CSV",
            data=csv_payload,
            file_name="financial_insights.csv",
            mime="text/csv",
            use_container_width=True,
        )


def _render_insight_list(title: str, items: list[InsightItem]) -> None:
    st.markdown(f'<div class="fi-section-title">{title}</div>', unsafe_allow_html=True)
    if not items:
        st.caption("No items explicitly reported.")
        return
    for item in items:
        meta = []
        if item.source_document:
            meta.append(item.source_document)
        if item.source_page is not None:
            meta.append(f"Page {item.source_page}")
        if item.is_estimate:
            meta.append("Estimate / Outlook")
        meta_str = f" *({' • '.join(meta)})*" if meta else ""
        st.markdown(f"- {item.statement}{meta_str}")
