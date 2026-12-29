"""Pydantic data models for documents, retrieval, sentiment, and structured extraction."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class DocumentStatus(str, Enum):
    """Processing status of an uploaded financial document."""

    PROCESSED = "processed"
    OCR_REQUIRED = "ocr_required"
    DUPLICATE = "duplicate"
    EMPTY = "empty"
    UNSUPPORTED = "unsupported"
    ERROR = "error"


class PageContent(BaseModel):
    """Extracted text content for a single page or logical section."""

    page_number: int = Field(ge=1, description="1-based page number.")
    text: str = Field(default="", description="Cleaned extracted text.")
    image_count: int = Field(default=0, ge=0, description="Number of embedded images detected on page.")
    char_count: int = Field(default=0, ge=0, description="Character count of cleaned text.")


class DocumentRecord(BaseModel):
    """Metadata record for an ingested document stored in the registry."""

    doc_id: str = Field(..., description="Unique identifier (short SHA-256 hash).")
    file_hash: str = Field(..., description="Full SHA-256 content hash for duplicate detection.")
    document_name: str = Field(..., description="Original uploaded filename.")
    source_file: str = Field(..., description="Stored path relative to data/uploads or absolute path.")
    file_extension: str = Field(..., description="Lowercase file extension including dot.")
    file_size_bytes: int = Field(default=0, ge=0)
    page_count: int = Field(default=0, ge=0)
    chunk_count: int = Field(default=0, ge=0)
    char_count: int = Field(default=0, ge=0)
    status: DocumentStatus = Field(default=DocumentStatus.PROCESSED)
    message: str = Field(default="", description="Human-readable processing note or error detail.")
    uploaded_at: str = Field(default_factory=_utc_now_iso)


class LoadedDocument(BaseModel):
    """Result of loading and cleaning a single document."""

    record: DocumentRecord
    pages: list[PageContent] = Field(default_factory=list)


class RetrievalResult(BaseModel):
    """A single chunk returned by semantic retrieval."""

    chunk_id: str
    content: str
    document_name: str
    page_number: int | None = None
    source_file: str = ""
    doc_id: str = ""
    score: float = Field(..., description="Cosine similarity score in [-1, 1].")
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def citation(self) -> str:
        """Return formatted source citation string."""
        if self.page_number is not None:
            return f"{self.document_name} (Page {self.page_number})"
        return self.document_name


class RAGResponse(BaseModel):
    """Response returned by the end-to-end RAG pipeline."""

    question: str
    answer: str
    sources: list[RetrievalResult] = Field(default_factory=list)
    mode: str = Field(
        default="rag",
        description="Response mode: 'rag', 'semantic_fallback', 'insufficient_context', or 'no_documents'.",
    )
    llm_available: bool = False
    model_used: str | None = None
    notice: str | None = None
    sufficient_context: bool = True


class SentimentLabel(str, Enum):
    """FinBERT sentiment classes."""

    POSITIVE = "positive"
    NEGATIVE = "negative"
    NEUTRAL = "neutral"


class PassageSentiment(BaseModel):
    """Sentiment prediction for a single text passage."""

    text: str
    label: SentimentLabel
    confidence: float = Field(ge=0.0, le=1.0)
    scores: dict[str, float] = Field(default_factory=dict)
    document_name: str = ""
    page_number: int | None = None
    doc_id: str = ""


class DocumentSentimentSummary(BaseModel):
    """Aggregated sentiment metrics for a document or corpus."""

    document_name: str
    total_passages: int = 0
    positive_count: int = 0
    negative_count: int = 0
    neutral_count: int = 0
    positive_ratio: float = 0.0
    negative_ratio: float = 0.0
    neutral_ratio: float = 0.0
    avg_confidence: float = 0.0
    net_sentiment_score: float = Field(
        default=0.0,
        description="Normalized score in [-1, 1]: (positive - negative) / total.",
    )
    overall_label: SentimentLabel = SentimentLabel.NEUTRAL
    top_positive: list[PassageSentiment] = Field(default_factory=list)
    top_negative: list[PassageSentiment] = Field(default_factory=list)
    passages: list[PassageSentiment] = Field(default_factory=list)


class CompanyInfo(BaseModel):
    """Company identification and reporting period metadata."""

    model_config = ConfigDict(extra="ignore")

    company_name: str | None = Field(default=None, description="Legal or reported name of the company.")
    reporting_period: str | None = Field(default=None, description="e.g., Q4 FY2025, FY2025, Nine Months Ended Sept 2025.")
    financial_year: str | None = Field(default=None, description="Fiscal year referenced, e.g., FY2025.")
    currency: str | None = Field(default=None, description="Primary reporting currency code or symbol, e.g., USD.")
    source_document: str | None = None
    source_page: int | None = None


class FinancialMetric(BaseModel):
    """Validated financial figure with unit, currency, period, and provenance."""

    model_config = ConfigDict(extra="ignore")

    value: float | None = Field(
        default=None,
        description="Numeric value if explicitly reported; null if unavailable. Do NOT convert missing values to 0.",
    )
    display_value: str | None = Field(
        default=None,
        description="Original formatted value as stated in document (e.g., '$142.8 million').",
    )
    unit: str | None = Field(
        default=None,
        description="Unit scale if stated (e.g., 'million', 'billion', '%', 'per share').",
    )
    currency: str | None = Field(default=None, description="Currency code if applicable, e.g., USD.")
    reporting_period: str | None = Field(default=None, description="Period this metric applies to.")
    is_estimate: bool = Field(
        default=False,
        description="True if described as guidance, forecast, projection, or estimate.",
    )
    source_document: str | None = None
    source_page: int | None = None
    source_excerpt: str | None = None

    @field_validator("value", mode="before")
    @classmethod
    def _coerce_numeric(cls, v: Any) -> float | None:
        if v is None or v == "" or str(v).strip().lower() in {"null", "none", "n/a", "na", "unavailable"}:
            return None
        if isinstance(v, (int, float)):
            return float(v)
        cleaned = str(v).strip().replace(",", "").replace("$", "").replace("€", "").replace("£", "").replace("%", "")
        # Handle accounting parentheses e.g. "(12.5)" -> -12.5
        if cleaned.startswith("(") and cleaned.endswith(")"):
            cleaned = "-" + cleaned[1:-1]
        try:
            return float(cleaned)
        except ValueError:
            return None


class FinancialMetrics(BaseModel):
    """Core financial statement metrics extracted from uploaded documents."""

    model_config = ConfigDict(extra="ignore")

    revenue: FinancialMetric = Field(default_factory=FinancialMetric)
    net_income: FinancialMetric = Field(default_factory=FinancialMetric)
    operating_income: FinancialMetric = Field(default_factory=FinancialMetric)
    total_assets: FinancialMetric = Field(default_factory=FinancialMetric)
    total_liabilities: FinancialMetric = Field(default_factory=FinancialMetric)
    cash_flow: FinancialMetric = Field(default_factory=FinancialMetric)
    eps: FinancialMetric = Field(default_factory=FinancialMetric)
    profit_margin: FinancialMetric = Field(default_factory=FinancialMetric)


class InsightItem(BaseModel):
    """Qualitative financial insight with source attribution."""

    model_config = ConfigDict(extra="ignore")

    statement: str = Field(..., description="Concise factual summary or insight.")
    category: str = Field(
        default="development",
        description="One of: development, risk, outlook, positive, negative.",
    )
    is_estimate: bool = Field(default=False, description="True for forward-looking guidance or interpretation.")
    source_document: str | None = None
    source_page: int | None = None


class FinancialExtractionResult(BaseModel):
    """Complete structured output from the financial information extraction module."""

    model_config = ConfigDict(extra="ignore")

    company_info: CompanyInfo = Field(default_factory=CompanyInfo)
    metrics: FinancialMetrics = Field(default_factory=FinancialMetrics)
    key_developments: list[InsightItem] = Field(default_factory=list)
    identified_risks: list[InsightItem] = Field(default_factory=list)
    management_outlook: list[InsightItem] = Field(default_factory=list)
    positive_highlights: list[InsightItem] = Field(default_factory=list)
    negative_highlights: list[InsightItem] = Field(default_factory=list)
    extraction_notes: str = Field(default="", description="Notes about coverage, missing fields, or extraction mode.")
    llm_available: bool = False
    model_used: str | None = None
    extracted_at: str = Field(default_factory=_utc_now_iso)
    status: str = Field(default="success", description="success | llm_unavailable | no_documents | error")
