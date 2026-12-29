"""Document ingestion pipeline supporting PDF (PyMuPDF), DOCX, and TXT files."""

from __future__ import annotations

import io
import re
from pathlib import Path
from typing import Iterable

from models.financial_schemas import DocumentRecord, DocumentStatus, LoadedDocument, PageContent
from utils.file_utils import compute_bytes_sha256, save_uploaded_bytes
from utils.logger import get_logger

logger = get_logger(__name__)


def clean_text(text: str) -> str:
    """Normalize whitespace and remove common extraction artifacts."""
    if not text:
        return ""
    # Replace non-breaking spaces and control characters (preserving newlines/tabs)
    text = text.replace("\u00a0", " ").replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    # Collapse hyphenated line breaks typical in multi-column PDFs (e.g., "profit-\nability")
    text = re.sub(r"([A-Za-z])-\n([a-z])", r"\1\2", text)
    # Collapse excessive horizontal whitespace per line
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    cleaned = "\n".join(lines)
    # Collapse 3+ consecutive blank lines down to 2
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


class DocumentLoader:
    """Extracts, cleans, validates, and tracks financial documents."""

    def __init__(
        self,
        supported_extensions: tuple[str, ...] = (".pdf", ".docx", ".txt"),
        max_file_size_mb: int = 25,
        min_chars_per_page: int = 30,
    ) -> None:
        self.supported_extensions = tuple(ext.lower() for ext in supported_extensions)
        self.max_file_size_bytes = max_file_size_mb * 1024 * 1024
        self.min_chars_per_page = min_chars_per_page

    def validate_file(self, filename: str, file_bytes: bytes) -> tuple[bool, DocumentStatus, str]:
        """Validate extension, size, and non-emptiness before parsing."""
        ext = Path(filename).suffix.lower()
        if ext not in self.supported_extensions:
            supported = ", ".join(self.supported_extensions)
            return (
                False,
                DocumentStatus.UNSUPPORTED,
                f"Unsupported file format '{ext or 'none'}'. Supported formats: {supported}.",
            )
        if not file_bytes or len(file_bytes) == 0:
            return False, DocumentStatus.EMPTY, "The uploaded file is empty (0 bytes)."
        if len(file_bytes) > self.max_file_size_bytes:
            max_mb = self.max_file_size_bytes // (1024 * 1024)
            return (
                False,
                DocumentStatus.ERROR,
                f"File exceeds the maximum allowed size of {max_mb} MB.",
            )
        return True, DocumentStatus.PROCESSED, ""

    def load_from_bytes(
        self,
        filename: str,
        file_bytes: bytes,
        existing_hashes: Iterable[str] | None = None,
        uploads_dir: Path | None = None,
        persist_file: bool = True,
    ) -> LoadedDocument:
        """Load and validate a document from raw bytes with duplicate detection."""
        ext = Path(filename).suffix.lower()
        file_hash = compute_bytes_sha256(file_bytes) if file_bytes else ""
        doc_id = file_hash[:12] if file_hash else "invalid"

        base_record = DocumentRecord(
            doc_id=doc_id,
            file_hash=file_hash,
            document_name=Path(filename).name,
            source_file="",
            file_extension=ext,
            file_size_bytes=len(file_bytes),
            status=DocumentStatus.ERROR,
        )

        # Duplicate check first (only for non-empty files)
        if existing_hashes and file_hash and file_hash in set(existing_hashes):
            base_record.status = DocumentStatus.DUPLICATE
            base_record.message = f"Duplicate document detected: '{base_record.document_name}' is already uploaded."
            logger.info("Skipping duplicate upload: %s (%s)", base_record.document_name, doc_id)
            return LoadedDocument(record=base_record, pages=[])

        # Validate extension, size, emptiness
        valid, err_status, err_msg = self.validate_file(filename, file_bytes)
        if not valid:
            base_record.status = err_status
            base_record.message = err_msg
            logger.warning("Validation failed for %s: %s", base_record.document_name, err_msg)
            return LoadedDocument(record=base_record, pages=[])

        try:
            if ext == ".pdf":
                pages, status, message = self._extract_pdf(file_bytes)
            elif ext == ".docx":
                pages, status, message = self._extract_docx(file_bytes)
            elif ext == ".txt":
                pages, status, message = self._extract_txt(file_bytes)
            else:
                pages, status, message = [], DocumentStatus.UNSUPPORTED, f"Unsupported format: {ext}"
        except Exception as exc:
            logger.exception("Failed to parse %s", base_record.document_name)
            base_record.status = DocumentStatus.ERROR
            base_record.message = f"Failed to parse document: {exc}"
            return LoadedDocument(record=base_record, pages=[])

        total_chars = sum(p.char_count for p in pages)
        base_record.page_count = len(pages)
        base_record.char_count = total_chars
        base_record.status = status
        base_record.message = message

        if status == DocumentStatus.PROCESSED and persist_file and uploads_dir is not None:
            saved_path = save_uploaded_bytes(file_bytes, base_record.document_name, uploads_dir, doc_id)
            base_record.source_file = str(saved_path)
            logger.info(
                "Ingested %s | pages=%d | chars=%d | doc_id=%s",
                base_record.document_name,
                len(pages),
                total_chars,
                doc_id,
            )
        else:
            base_record.source_file = base_record.document_name

        return LoadedDocument(record=base_record, pages=pages)

    def load_from_path(
        self,
        file_path: Path,
        existing_hashes: Iterable[str] | None = None,
        uploads_dir: Path | None = None,
        persist_file: bool = False,
    ) -> LoadedDocument:
        """Load a document directly from a filesystem path."""
        path = Path(file_path)
        if not path.exists() or not path.is_file():
            record = DocumentRecord(
                doc_id="missing",
                file_hash="",
                document_name=path.name,
                source_file=str(path),
                file_extension=path.suffix.lower(),
                status=DocumentStatus.ERROR,
                message=f"File not found: {path}",
            )
            return LoadedDocument(record=record, pages=[])
        loaded = self.load_from_bytes(
            filename=path.name,
            file_bytes=path.read_bytes(),
            existing_hashes=existing_hashes,
            uploads_dir=uploads_dir,
            persist_file=persist_file,
        )
        if not persist_file:
            loaded.record.source_file = str(path)
        return loaded

    def _extract_pdf(self, file_bytes: bytes) -> tuple[list[PageContent], DocumentStatus, str]:
        """Extract page-by-page text from PDF using PyMuPDF and detect scanned pages."""
        import fitz  # PyMuPDF

        try:
            doc = fitz.open(stream=file_bytes, filetype="pdf")
        except Exception as exc:
            return [], DocumentStatus.ERROR, f"Corrupted or unreadable PDF file: {exc}"

        pages: list[PageContent] = []
        total_images = 0
        low_text_image_pages = 0

        try:
            if doc.is_encrypted:
                return [], DocumentStatus.ERROR, "PDF is password-protected/encrypted. Please unlock it first."
            if len(doc) == 0:
                return [], DocumentStatus.EMPTY, "PDF contains no pages."

            for page_idx in range(len(doc)):
                page = doc[page_idx]
                raw_text = page.get_text("text") or ""
                cleaned = clean_text(raw_text)
                img_count = len(page.get_images(full=False))
                total_images += img_count

                if len(cleaned) < self.min_chars_per_page and img_count > 0:
                    low_text_image_pages += 1

                pages.append(
                    PageContent(
                        page_number=page_idx + 1,
                        text=cleaned,
                        image_count=img_count,
                        char_count=len(cleaned),
                    )
                )
        finally:
            doc.close()

        non_empty_pages = [p for p in pages if p.char_count > 0]
        total_chars = sum(p.char_count for p in pages)

        # Detect scanned PDFs where images are present but text is missing/minimal
        if total_chars < self.min_chars_per_page and total_images > 0:
            return (
                pages,
                DocumentStatus.OCR_REQUIRED,
                "Scanned PDF detected: pages contain images with little or no embedded text. "
                "OCR processing (e.g., Tesseract / ocrmypdf) is required before indexing.",
            )

        if len(pages) > 0 and low_text_image_pages / len(pages) >= 0.7 and total_chars < len(pages) * self.min_chars_per_page:
            return (
                pages,
                DocumentStatus.OCR_REQUIRED,
                f"Mostly scanned PDF detected ({low_text_image_pages}/{len(pages)} pages appear image-based). "
                "OCR is recommended for reliable analysis.",
            )

        if not non_empty_pages or total_chars == 0:
            return pages, DocumentStatus.EMPTY, "No extractable text found in the PDF."

        note = f"Successfully extracted {len(non_empty_pages)}/{len(pages)} page(s)."
        if low_text_image_pages > 0:
            note += f" Note: {low_text_image_pages} page(s) contain images with minimal text and may benefit from OCR."
        return pages, DocumentStatus.PROCESSED, note

    def _extract_docx(self, file_bytes: bytes) -> tuple[list[PageContent], DocumentStatus, str]:
        """Extract paragraphs and structured tables from DOCX files."""
        import docx

        try:
            document = docx.Document(io.BytesIO(file_bytes))
        except Exception as exc:
            return [], DocumentStatus.ERROR, f"Corrupted or unreadable DOCX file: {exc}"

        parts: list[str] = []
        for para in document.paragraphs:
            text = para.text.strip()
            if text:
                parts.append(text)

        # Include tables formatted cleanly as pipe-delimited rows
        for table_idx, table in enumerate(document.tables, start=1):
            table_rows: list[str] = []
            for row in table.rows:
                cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
                if any(cells):
                    table_rows.append(" | ".join(cells))
            if table_rows:
                parts.append(f"[Table {table_idx}]\n" + "\n".join(table_rows))

        combined = clean_text("\n\n".join(parts))
        if not combined:
            return [], DocumentStatus.EMPTY, "DOCX file contains no extractable text."

        # Check explicit page breaks to approximate page numbers where present
        pages = self._split_docx_logical_pages(document, combined)
        return (
            pages,
            DocumentStatus.PROCESSED,
            f"Successfully extracted DOCX content ({len(pages)} logical section(s)/page(s), {len(document.tables)} table(s)).",
        )

    def _split_docx_logical_pages(self, document, fallback_text: str) -> list[PageContent]:
        """Split DOCX content on explicit page breaks when available; otherwise return 1 logical page."""
        current_lines: list[str] = []
        pages: list[PageContent] = []
        page_num = 1
        found_break = False

        for para in document.paragraphs:
            text = para.text.strip()
            if text:
                current_lines.append(text)
            xml = para._p.xml
            if 'w:type="page"' in xml or "lastRenderedPageBreak" in xml:
                found_break = True
                page_text = clean_text("\n\n".join(current_lines))
                if page_text:
                    pages.append(
                        PageContent(page_number=page_num, text=page_text, char_count=len(page_text))
                    )
                    page_num += 1
                    current_lines = []

        if found_break:
            tail = clean_text("\n\n".join(current_lines))
            if tail:
                pages.append(PageContent(page_number=page_num, text=tail, char_count=len(tail)))
            # Append tables to last page so tabular figures are never dropped
            if pages and document.tables:
                table_blocks: list[str] = []
                for idx, table in enumerate(document.tables, start=1):
                    rows = [" | ".join(c.text.strip().replace("\n", " ") for c in r.cells) for r in table.rows]
                    rows = [r for r in rows if r.replace("|", "").strip()]
                    if rows:
                        table_blocks.append(f"[Table {idx}]\n" + "\n".join(rows))
                if table_blocks:
                    extra = clean_text("\n\n".join(table_blocks))
                    combined = clean_text(pages[-1].text + "\n\n" + extra)
                    pages[-1] = PageContent(page_number=pages[-1].page_number, text=combined, char_count=len(combined))
            if pages:
                return pages

        return [PageContent(page_number=1, text=fallback_text, char_count=len(fallback_text))]

    def _extract_txt(self, file_bytes: bytes) -> tuple[list[PageContent], DocumentStatus, str]:
        """Extract text from TXT files with encoding fallback and form-feed page splitting."""
        raw_text: str | None = None
        for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
            try:
                raw_text = file_bytes.decode(encoding)
                break
            except UnicodeDecodeError:
                continue

        if raw_text is None:
            return [], DocumentStatus.ERROR, "Unable to decode text file encoding."

        # Respect form-feed (\f) page markers if present in financial reports
        raw_pages = raw_text.split("\f")
        pages: list[PageContent] = []
        for idx, page_raw in enumerate(raw_pages, start=1):
            cleaned = clean_text(page_raw)
            if cleaned:
                pages.append(PageContent(page_number=idx, text=cleaned, char_count=len(cleaned)))

        if not pages:
            return [], DocumentStatus.EMPTY, "Text file contains only whitespace or no readable text."

        return pages, DocumentStatus.PROCESSED, f"Successfully extracted {len(pages)} page(s) from TXT."
