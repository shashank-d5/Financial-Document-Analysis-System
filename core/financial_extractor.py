"""Structured financial information extraction using LLMs and Pydantic validation."""

from __future__ import annotations

import json

from langchain_core.output_parsers import StrOutputParser

from core.llm_provider import BaseLLMProvider
from core.vector_store import FinancialVectorStore
from models.financial_schemas import FinancialExtractionResult, RetrievalResult
from prompts.extraction_prompt import build_extraction_prompt
from utils.helpers import extract_json_object, format_context_for_llm
from utils.logger import get_logger

logger = get_logger(__name__)

# Targeted queries used to gather the highest-signal excerpts for extraction
_EXTRACTION_QUERIES = [
    "company name reporting period fiscal year total revenue net income operating income",
    "total assets total liabilities balance sheet cash flow operating cash flow free cash flow",
    "earnings per share EPS diluted profit margin gross margin operating margin",
    "key developments risks risk factors uncertainties litigation supply chain competition",
    "management outlook guidance forecast next year growth expectations highlights",
]

_COMPACT_SCHEMA_TEMPLATE = {
    "company_info": {
        "company_name": "string or null",
        "reporting_period": "string or null",
        "financial_year": "string or null",
        "currency": "string or null",
        "source_document": "string or null",
        "source_page": "integer or null",
    },
    "metrics": {
        "revenue": {
            "value": "number or null",
            "display_value": "string or null",
            "unit": "string or null",
            "currency": "string or null",
            "reporting_period": "string or null",
            "is_estimate": "boolean",
            "source_document": "string or null",
            "source_page": "integer or null",
            "source_excerpt": "string or null",
        },
        "net_income": "same structure as revenue",
        "operating_income": "same structure as revenue",
        "total_assets": "same structure as revenue",
        "total_liabilities": "same structure as revenue",
        "cash_flow": "same structure as revenue",
        "eps": "same structure as revenue",
        "profit_margin": "same structure as revenue",
    },
    "key_developments": [
        {
            "statement": "string",
            "category": "development",
            "is_estimate": "boolean",
            "source_document": "string or null",
            "source_page": "integer or null",
        }
    ],
    "identified_risks": ["same structure with category='risk'"],
    "management_outlook": ["same structure with category='outlook'"],
    "positive_highlights": ["same structure with category='positive'"],
    "negative_highlights": ["same structure with category='negative'"],
    "extraction_notes": "string describing any missing fields, ambiguity, or caveats",
}


class FinancialInformationExtractor:
    """Extracts schema-constrained, source-attributed financial insights from indexed documents."""

    def __init__(
        self,
        vector_store: FinancialVectorStore,
        llm_provider: BaseLLMProvider,
        max_context_chunks: int = 12,
    ) -> None:
        self.vector_store = vector_store
        self.llm_provider = llm_provider
        self.max_context_chunks = max_context_chunks
        self.prompt = build_extraction_prompt()

    def _gather_relevant_chunks(self, doc_ids: set[str] | None = None) -> list[RetrievalResult]:
        """Collect unique high-signal chunks covering financial statements, risks, and outlook."""
        if not self.vector_store.is_ready:
            return []

        seen_ids: set[str] = set()
        collected: list[RetrievalResult] = []

        # Include first chunk(s) to reliably capture company header & reporting period
        for doc in self.vector_store.chunks:
            meta = doc.metadata or {}
            if doc_ids and meta.get("doc_id") not in doc_ids:
                continue
            chunk_id = str(meta.get("chunk_id", ""))
            if meta.get("page_number") == 1 and chunk_id not in seen_ids:
                seen_ids.add(chunk_id)
                collected.append(
                    RetrievalResult(
                        chunk_id=chunk_id,
                        content=doc.page_content,
                        document_name=str(meta.get("document_name", "Unknown")),
                        page_number=meta.get("page_number"),
                        source_file=str(meta.get("source_file", "")),
                        doc_id=str(meta.get("doc_id", "")),
                        score=1.0,
                        metadata=dict(meta),
                    )
                )
                if len(collected) >= 3:
                    break

        for query in _EXTRACTION_QUERIES:
            hits = self.vector_store.search(query=query, top_k=3, doc_ids=doc_ids)
            for hit in hits:
                if hit.chunk_id not in seen_ids:
                    seen_ids.add(hit.chunk_id)
                    collected.append(hit)
                    if len(collected) >= self.max_context_chunks:
                        return collected

        return collected

    def extract(self, doc_ids: set[str] | None = None) -> FinancialExtractionResult:
        """Run structured financial extraction and validate output with Pydantic."""
        if not self.vector_store.is_ready:
            return FinancialExtractionResult(
                status="no_documents",
                llm_available=self.llm_provider.is_available(),
                extraction_notes="No indexed documents available. Upload and index a document first.",
            )

        if not self.llm_provider.is_available():
            return FinancialExtractionResult(
                status="llm_unavailable",
                llm_available=False,
                extraction_notes=(
                    "Structured financial extraction requires a configured LLM API key. "
                    "Set GROQ_API_KEY (or OPENAI_API_KEY) in your .env file and re-run extraction. "
                    "Semantic search and FinBERT sentiment analysis remain fully functional without an API key."
                ),
            )

        chunks = self._gather_relevant_chunks(doc_ids=doc_ids)
        if not chunks:
            return FinancialExtractionResult(
                status="no_documents",
                llm_available=True,
                extraction_notes="No chunks matched the selected documents.",
            )

        context = format_context_for_llm(chunks)
        schema_str = json.dumps(_COMPACT_SCHEMA_TEMPLATE, indent=2)

        try:
            chat_model = self.llm_provider.get_chat_model()
            chain = self.prompt | chat_model | StrOutputParser()
            raw_output = chain.invoke({"schema_description": schema_str, "context": context})
            parsed_dict = extract_json_object(raw_output)
            return self.validate_extraction_payload(
                parsed_dict,
                model_used=f"{self.llm_provider.provider_name} / {self.llm_provider.model_name}",
            )
        except Exception as exc:
            logger.exception("Structured financial extraction failed.")
            return FinancialExtractionResult(
                status="error",
                llm_available=True,
                model_used=f"{self.llm_provider.provider_name} / {self.llm_provider.model_name}",
                extraction_notes=f"Extraction failed: {exc}",
            )

    @staticmethod
    def validate_extraction_payload(
        payload: dict,
        model_used: str | None = None,
    ) -> FinancialExtractionResult:
        """Validate a raw dictionary into a strict FinancialExtractionResult schema."""
        validated = FinancialExtractionResult.model_validate(payload)
        validated.llm_available = True
        validated.model_used = model_used
        validated.status = "success"
        return validated
