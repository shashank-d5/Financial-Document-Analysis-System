"""Tests for document ingestion, text cleaning, validation, and duplicate detection."""

from __future__ import annotations

from pathlib import Path

from core.document_loader import DocumentLoader, clean_text
from models.financial_schemas import DocumentStatus


def test_clean_text_removes_artifacts_and_normalizes_whitespace() -> None:
    raw = "Total   revenue\u00a0reached\n\n\n\n$486.4M.\r\nProfit-\nability improved!\x00"
    cleaned = clean_text(raw)
    assert "\u00a0" not in cleaned
    assert "\x00" not in cleaned
    assert "\n\n\n" not in cleaned
    assert "Profitability improved!" in cleaned
    assert "Total revenue reached" in cleaned


def test_pdf_extraction_preserves_page_numbers(sample_pdf_bytes: bytes, tmp_path: Path) -> None:
    loader = DocumentLoader()
    loaded = loader.load_from_bytes("zenith_fy2025.pdf", sample_pdf_bytes, uploads_dir=tmp_path)

    assert loaded.record.status == DocumentStatus.PROCESSED
    assert loaded.record.page_count == 2
    assert "125.0 million" in loaded.pages[0].text
    assert loaded.pages[0].page_number == 1
    assert "28.4 million" in loaded.pages[1].text
    assert loaded.pages[1].page_number == 2
    assert Path(loaded.record.source_file).exists()


def test_docx_extraction_includes_paragraphs_and_tables(sample_docx_bytes: bytes) -> None:
    loader = DocumentLoader()
    loaded = loader.load_from_bytes("orion.docx", sample_docx_bytes, persist_file=False)

    assert loaded.record.status == DocumentStatus.PROCESSED
    full_text = "\n".join(p.text for p in loaded.pages)
    assert "Orion Manufacturing" in full_text
    assert "19.2 million" in full_text
    assert "$210.5M" in full_text


def test_scanned_pdf_triggers_ocr_required(scanned_pdf_bytes: bytes) -> None:
    loader = DocumentLoader()
    loaded = loader.load_from_bytes("scan.pdf", scanned_pdf_bytes, persist_file=False)

    assert loaded.record.status == DocumentStatus.OCR_REQUIRED
    assert "OCR" in loaded.record.message


def test_empty_file_and_whitespace_txt_handled_gracefully() -> None:
    loader = DocumentLoader()
    empty_res = loader.load_from_bytes("empty.txt", b"", persist_file=False)
    assert empty_res.record.status == DocumentStatus.EMPTY

    ws_res = loader.load_from_bytes("blank.txt", b"   \n\n\t  ", persist_file=False)
    assert ws_res.record.status == DocumentStatus.EMPTY


def test_unsupported_and_corrupted_files_handled_gracefully() -> None:
    loader = DocumentLoader()
    unsup = loader.load_from_bytes("data.exe", b"binary", persist_file=False)
    assert unsup.record.status == DocumentStatus.UNSUPPORTED

    corrupt_pdf = loader.load_from_bytes("broken.pdf", b"%PDF-not-a-valid-file", persist_file=False)
    assert corrupt_pdf.record.status == DocumentStatus.ERROR

    corrupt_docx = loader.load_from_bytes("broken.docx", b"not-a-zip-archive", persist_file=False)
    assert corrupt_docx.record.status == DocumentStatus.ERROR


def test_duplicate_detection_by_sha256(sample_pdf_bytes: bytes) -> None:
    loader = DocumentLoader()
    first = loader.load_from_bytes("report_a.pdf", sample_pdf_bytes, persist_file=False)
    assert first.record.status == DocumentStatus.PROCESSED

    second = loader.load_from_bytes(
        "report_copy.pdf",
        sample_pdf_bytes,
        existing_hashes={first.record.file_hash},
        persist_file=False,
    )
    assert second.record.status == DocumentStatus.DUPLICATE
    assert "duplicate" in second.record.message.lower()
