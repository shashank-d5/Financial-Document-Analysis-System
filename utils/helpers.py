"""General formatting, JSON parsing, and citation helper utilities."""

from __future__ import annotations

import json
import re
from typing import Any

from models.financial_schemas import FinancialExtractionResult, RetrievalResult


def format_bytes(num_bytes: int) -> str:
    """Format byte counts into human-readable units."""
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / (1024 * 1024):.2f} MB"


def format_context_for_llm(results: list[RetrievalResult]) -> str:
    """Construct numbered, source-attributed context blocks for LLM prompting."""
    if not results:
        return ""
    blocks: list[str] = []
    for idx, res in enumerate(results, start=1):
        page_label = f"Page {res.page_number}" if res.page_number is not None else "Page N/A"
        header = (
            f"[Excerpt {idx} | Document: {res.document_name} | {page_label} "
            f"| Chunk: {res.chunk_id} | Similarity: {res.score:.3f}]"
        )
        blocks.append(f"{header}\n{res.content.strip()}")
    return "\n\n---\n\n".join(blocks)


def extract_json_object(text: str) -> dict[str, Any]:
    """Extract and parse a JSON object from raw LLM output (handles fenced code blocks)."""
    cleaned = text.strip()
    if not cleaned:
        raise ValueError("LLM returned an empty response.")

    # Direct parse attempt
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    # Strip markdown ```json ... ``` fences
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        try:
            parsed = json.loads(fenced.group(1))
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

    # Fallback: locate outermost {...}
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        candidate = cleaned[start : end + 1]
        parsed = json.loads(candidate)
        if isinstance(parsed, dict):
            return parsed

    raise ValueError("Could not locate a valid JSON object in LLM response.")


def extraction_to_flat_rows(result: FinancialExtractionResult) -> list[dict[str, Any]]:
    """Flatten a FinancialExtractionResult into rows suitable for CSV export."""
    rows: list[dict[str, Any]] = []

    info = result.company_info
    for field_name, label in [
        ("company_name", "Company Name"),
        ("reporting_period", "Reporting Period"),
        ("financial_year", "Financial Year"),
        ("currency", "Primary Currency"),
    ]:
        val = getattr(info, field_name)
        rows.append(
            {
                "section": "company_info",
                "item": label,
                "value": val if val is not None else "",
                "display_value": val if val is not None else "Unavailable",
                "unit": "",
                "currency": info.currency or "",
                "reporting_period": info.reporting_period or "",
                "is_estimate": False,
                "source_document": info.source_document or "",
                "source_page": info.source_page if info.source_page is not None else "",
            }
        )

    metric_labels = {
        "revenue": "Revenue",
        "net_income": "Net Income",
        "operating_income": "Operating Income",
        "total_assets": "Total Assets",
        "total_liabilities": "Total Liabilities",
        "cash_flow": "Cash Flow",
        "eps": "Earnings Per Share (EPS)",
        "profit_margin": "Profit Margin",
    }
    for attr, label in metric_labels.items():
        metric = getattr(result.metrics, attr)
        rows.append(
            {
                "section": "financial_metric",
                "item": label,
                "value": metric.value if metric.value is not None else "",
                "display_value": metric.display_value if metric.display_value is not None else "Unavailable",
                "unit": metric.unit or "",
                "currency": metric.currency or "",
                "reporting_period": metric.reporting_period or "",
                "is_estimate": metric.is_estimate,
                "source_document": metric.source_document or "",
                "source_page": metric.source_page if metric.source_page is not None else "",
            }
        )

    for section_name, items in [
        ("key_development", result.key_developments),
        ("identified_risk", result.identified_risks),
        ("management_outlook", result.management_outlook),
        ("positive_highlight", result.positive_highlights),
        ("negative_highlight", result.negative_highlights),
    ]:
        for item in items:
            rows.append(
                {
                    "section": section_name,
                    "item": item.category,
                    "value": "",
                    "display_value": item.statement,
                    "unit": "",
                    "currency": "",
                    "reporting_period": "",
                    "is_estimate": item.is_estimate,
                    "source_document": item.source_document or "",
                    "source_page": item.source_page if item.source_page is not None else "",
                }
            )

    return rows


def truncate_text(text: str, max_chars: int = 240) -> str:
    """Truncate text cleanly at a word boundary."""
    stripped = text.strip()
    if len(stripped) <= max_chars:
        return stripped
    return stripped[: max_chars - 3].rsplit(" ", 1)[0].rstrip(" ,.;:") + "..."
