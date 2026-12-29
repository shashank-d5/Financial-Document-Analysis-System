"""Tests for text chunking, metadata preservation, and FinBERT passage segmentation."""

from __future__ import annotations

import pytest

from core.text_processor import TextProcessor
from models.financial_schemas import LoadedDocument


def test_chunking_preserves_metadata_and_respects_size(loaded_sample_report: LoadedDocument) -> None:
    processor = TextProcessor(chunk_size=1000, chunk_overlap=200)
    chunks = processor.chunk_document(loaded_sample_report)

    assert len(chunks) >= 5
    seen_ids = set()
    for chunk in chunks:
        assert len(chunk.page_content) <= 1050
        meta = chunk.metadata
        assert meta["document_name"] == "acme_corp_fy2025_report.txt"
        assert meta["doc_id"] == loaded_sample_report.record.doc_id
        assert isinstance(meta["page_number"], int) and meta["page_number"] >= 1
        assert meta["chunk_id"] not in seen_ids
        seen_ids.add(meta["chunk_id"])


def test_invalid_chunk_parameters_raise_value_error() -> None:
    with pytest.raises(ValueError):
        TextProcessor(chunk_size=0, chunk_overlap=0)
    with pytest.raises(ValueError):
        TextProcessor(chunk_size=500, chunk_overlap=500)


def test_passage_segmentation_for_sentiment(loaded_sample_report: LoadedDocument) -> None:
    passages = TextProcessor.extract_passages_for_sentiment(
        loaded_sample_report, min_chars=35, max_chars=450, max_passages=100
    )
    assert len(passages) > 5
    for p in passages:
        assert 35 <= len(p["text"]) <= 450
        assert p["document_name"] == "acme_corp_fy2025_report.txt"
        assert isinstance(p["page_number"], int)
