"""Shared pytest fixtures for unit and integration tests."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path

import docx
import numpy as np
import pytest
from langchain_core.embeddings import Embeddings
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from core.document_loader import DocumentLoader
from models.financial_schemas import LoadedDocument

SAMPLE_REPORT_PATH = Path(__file__).resolve().parent.parent / "sample_data" / "acme_corp_fy2025_report.txt"


class DeterministicKeywordEmbeddings(Embeddings):
    """Fast, deterministic offline embedding stub for unit tests.

    Maps simple financial topic keywords onto orthogonal dimensions so similarity
    search behaves meaningfully without loading a neural model in unit tests.
    """

    TOPICS = [
        ("revenue", "sales", "turnover", "growth", "subscription"),
        ("profit", "income", "margin", "eps", "earnings"),
        ("cash", "liquidity", "expenditure", "flow", "balance"),
        ("risk", "cybersecurity", "competition", "litigation", "headwind"),
        ("outlook", "guidance", "forecast", "2026", "projection"),
        ("asset", "liability", "equity", "debt", "sheet"),
    ]

    def __init__(self, dim: int = 32) -> None:
        self.dim = dim

    def _encode(self, text: str) -> list[float]:
        vec = np.zeros(self.dim, dtype=np.float32)
        low = text.lower()
        for topic_idx, words in enumerate(self.TOPICS):
            score = sum(low.count(w) for w in words)
            vec[topic_idx] = float(score)
        # Small hash-based lexical tail for exact term differentiation
        for token in set(low.split()):
            h = int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16)
            slot = len(self.TOPICS) + (h % (self.dim - len(self.TOPICS)))
            vec[slot] += 0.25
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        else:
            vec[0] = 1.0
        return vec.tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._encode(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._encode(text)


@pytest.fixture
def fake_embeddings() -> DeterministicKeywordEmbeddings:
    return DeterministicKeywordEmbeddings(dim=32)


@pytest.fixture
def sample_pdf_bytes() -> bytes:
    """Create a real 2-page PDF in memory using ReportLab."""
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)
    c.drawString(72, 720, "Zenith Holdings FY2025 Annual Report")
    c.drawString(72, 700, "Total revenue for FY2025 was $125.0 million, up 14% year over year.")
    c.showPage()
    c.drawString(72, 720, "Risk Factors and Cash Flow")
    c.drawString(72, 700, "Operating cash flow reached $28.4 million. Primary risk is supply chain volatility.")
    c.showPage()
    c.save()
    return buf.getvalue()


@pytest.fixture
def scanned_pdf_bytes() -> bytes:
    """Create an image-only PDF with zero embedded text to test scanned PDF detection."""
    import fitz

    doc = fitz.open()
    page = doc.new_page(width=400, height=400)
    # Create a tiny solid RGB pixmap and insert it as an image
    pix = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 50, 50), 0)
    pix.set_rect(pix.irect, (200, 200, 200))
    page.insert_image(fitz.Rect(20, 20, 380, 380), pixmap=pix)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


@pytest.fixture
def sample_docx_bytes() -> bytes:
    """Create a real DOCX document with paragraphs and a financial table."""
    document = docx.Document()
    document.add_heading("Orion Manufacturing FY2025 Summary", level=1)
    document.add_paragraph("Net income improved to $19.2 million with strong operating cash flow.")
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Metric"
    table.cell(0, 1).text = "FY2025"
    table.cell(1, 0).text = "Revenue"
    table.cell(1, 1).text = "$210.5M"
    buf = io.BytesIO()
    document.save(buf)
    return buf.getvalue()


@pytest.fixture
def loaded_sample_report() -> LoadedDocument:
    """Load the repository's synthetic Acme Corp FY2025 report."""
    loader = DocumentLoader()
    return loader.load_from_path(SAMPLE_REPORT_PATH, persist_file=False)
