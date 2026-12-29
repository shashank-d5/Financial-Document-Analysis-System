"""Tests for structured financial extraction schema validation and LLM-missing fallback."""

from __future__ import annotations

import json

from core.financial_extractor import FinancialInformationExtractor
from core.llm_provider import GroqLLMProvider
from core.text_processor import TextProcessor
from core.vector_store import FinancialVectorStore
from models.financial_schemas import FinancialExtractionResult, FinancialMetric, LoadedDocument
from utils.helpers import extract_json_object, extraction_to_flat_rows


def test_metric_distinguishes_null_from_zero() -> None:
    missing = FinancialMetric(value=None, display_value=None)
    explicit_zero = FinancialMetric(value=0.0, display_value="$0")
    na_string = FinancialMetric(value="N/A")
    accounting_neg = FinancialMetric(value="(14.5)")

    assert missing.value is None
    assert explicit_zero.value == 0.0
    assert na_string.value is None
    assert accounting_neg.value == -14.5


def test_extract_json_object_handles_fenced_blocks() -> None:
    raw = 'Here is the result:\n```json\n{"company_info": {"company_name": "Acme"}}\n```'
    parsed = extract_json_object(raw)
    assert parsed["company_info"]["company_name"] == "Acme"


def test_validate_extraction_payload_and_csv_export() -> None:
    payload = {
        "company_info": {
            "company_name": "Acme Cloud Technologies Inc.",
            "reporting_period": "FY2025",
            "financial_year": "FY2025",
            "currency": "USD",
            "source_document": "acme_corp_fy2025_report.txt",
            "source_page": 1,
        },
        "metrics": {
            "revenue": {
                "value": 486.4,
                "display_value": "$486.4 million",
                "unit": "million",
                "currency": "USD",
                "reporting_period": "FY2025",
                "is_estimate": False,
                "source_document": "acme_corp_fy2025_report.txt",
                "source_page": 1,
            },
            "eps": {
                "value": None,
                "display_value": None,
            },
        },
        "identified_risks": [
            {
                "statement": "Cybersecurity breach could trigger regulatory fines.",
                "category": "risk",
                "is_estimate": False,
                "source_document": "acme_corp_fy2025_report.txt",
                "source_page": 4,
            }
        ],
    }
    validated = FinancialInformationExtractor.validate_extraction_payload(payload, model_used="test-model")
    assert isinstance(validated, FinancialExtractionResult)
    assert validated.metrics.revenue.value == 486.4
    assert validated.metrics.eps.value is None
    assert validated.metrics.net_income.value is None
    assert json.loads(validated.model_dump_json())["metrics"]["eps"]["value"] is None

    rows = extraction_to_flat_rows(validated)
    assert any(r["item"] == "Revenue" and r["value"] == 486.4 for r in rows)
    assert any(r["item"] == "Earnings Per Share (EPS)" and r["value"] == "" for r in rows)


def test_extractor_handles_missing_llm_credentials(
    loaded_sample_report: LoadedDocument, fake_embeddings
) -> None:
    chunks = TextProcessor().chunk_document(loaded_sample_report)
    store = FinancialVectorStore(embedding_service=fake_embeddings, model_name="test-stub")
    store.build_from_documents(chunks)

    extractor = FinancialInformationExtractor(vector_store=store, llm_provider=GroqLLMProvider(api_key=""))
    result = extractor.extract()

    assert result.status == "llm_unavailable"
    assert result.llm_available is False
    assert "GROQ_API_KEY" in result.extraction_notes
