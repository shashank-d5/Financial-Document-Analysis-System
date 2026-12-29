"""Prompt templates for schema-constrained structured financial information extraction."""

from langchain_core.prompts import ChatPromptTemplate

EXTRACTION_SYSTEM_PROMPT = """You are an expert financial data extraction engine.
Extract structured financial information from the provided document excerpts and return ONLY a valid JSON object matching the exact schema below.

Critical accuracy rules:
1. Extract ONLY facts explicitly supported by the provided excerpts.
2. If a field or metric is NOT present in the excerpts, return null (JSON null) — NEVER use 0, empty strings, or guessed values for missing data.
3. Distinguish true zero values explicitly reported in the text (0.0) from unavailable data (null).
4. Preserve exact currency, unit scale (e.g., 'million', 'billion', '%'), and reporting period for every metric.
5. Set "is_estimate": true for any guidance, forecast, projection, target, or analyst interpretation.
6. Attribute every extracted company field, metric, and insight to its exact "source_document" and "source_page" from the excerpt headers.
7. Return pure JSON only — no Markdown explanations before or after the JSON object."""

EXTRACTION_USER_PROMPT = """Extract structured financial information from the following document excerpts.

Required JSON schema:
{schema_description}

Document Excerpts:
{context}

Return ONLY the JSON object."""


def build_extraction_prompt() -> ChatPromptTemplate:
    """Return the LangChain ChatPromptTemplate for structured financial extraction."""
    return ChatPromptTemplate.from_messages(
        [
            ("system", EXTRACTION_SYSTEM_PROMPT),
            ("human", EXTRACTION_USER_PROMPT),
        ]
    )
