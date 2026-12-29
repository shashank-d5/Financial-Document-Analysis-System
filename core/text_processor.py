"""Text chunking and sentence segmentation using LangChain RecursiveCharacterTextSplitter."""

from __future__ import annotations

import re

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from models.financial_schemas import LoadedDocument
from utils.logger import get_logger

logger = get_logger(__name__)

# Matches sentence boundaries while avoiding splits on common abbreviations/decimals
_SENTENCE_SPLIT_RE = re.compile(
    r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])"
)


class TextProcessor:
    """Splits extracted financial documents into metadata-rich LangChain chunks."""

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive.")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and strictly less than chunk_size.")

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", "; ", ", ", " ", ""],
            is_separator_regex=False,
        )

    def chunk_document(self, loaded_doc: LoadedDocument) -> list[Document]:
        """Chunk all non-empty pages of a LoadedDocument while preserving metadata."""
        record = loaded_doc.record
        chunks: list[Document] = []
        chunk_counter = 0

        for page in loaded_doc.pages:
            if not page.text or not page.text.strip():
                continue

            page_splits = self.splitter.split_text(page.text)
            for split_idx, chunk_text in enumerate(page_splits):
                text = chunk_text.strip()
                if not text:
                    continue
                chunk_counter += 1
                chunk_id = f"{record.doc_id}_p{page.page_number}_c{chunk_counter}"
                metadata = {
                    "chunk_id": chunk_id,
                    "doc_id": record.doc_id,
                    "document_name": record.document_name,
                    "page_number": page.page_number,
                    "source_file": record.source_file,
                    "page_chunk_index": split_idx,
                    "char_count": len(text),
                }
                chunks.append(Document(page_content=text, metadata=metadata))

        logger.info(
            "Chunked %s into %d chunk(s) (size=%d, overlap=%d)",
            record.document_name,
            len(chunks),
            self.chunk_size,
            self.chunk_overlap,
        )
        return chunks

    def chunk_documents(self, loaded_docs: list[LoadedDocument]) -> list[Document]:
        """Chunk multiple documents in sequence."""
        all_chunks: list[Document] = []
        for doc in loaded_docs:
            all_chunks.extend(self.chunk_document(doc))
        return all_chunks

    @staticmethod
    def extract_passages_for_sentiment(
        loaded_doc: LoadedDocument,
        min_chars: int = 35,
        max_chars: int = 450,
        max_passages: int = 120,
    ) -> list[dict]:
        """Segment a document into coherent financial sentences/passages for FinBERT."""
        passages: list[dict] = []
        record = loaded_doc.record

        for page in loaded_doc.pages:
            if not page.text.strip():
                continue

            paragraphs = [p.strip() for p in re.split(r"\n{2,}", page.text) if p.strip()]
            for para in paragraphs:
                # Skip table-like delimiter-heavy separator lines or tiny headers
                if len(para) < min_chars:
                    continue

                if len(para) <= max_chars:
                    passages.append(
                        {
                            "text": para,
                            "document_name": record.document_name,
                            "page_number": page.page_number,
                            "doc_id": record.doc_id,
                        }
                    )
                else:
                    # Split long paragraphs into sentences, regrouping short adjacent sentences
                    sentences = _SENTENCE_SPLIT_RE.split(para.replace("\n", " "))
                    buffer = ""
                    for sent in sentences:
                        s = sent.strip()
                        if not s:
                            continue
                        if len(buffer) + len(s) + 1 <= max_chars:
                            buffer = f"{buffer} {s}".strip()
                        else:
                            if len(buffer) >= min_chars:
                                passages.append(
                                    {
                                        "text": buffer,
                                        "document_name": record.document_name,
                                        "page_number": page.page_number,
                                        "doc_id": record.doc_id,
                                    }
                                )
                            buffer = s[:max_chars] if len(s) > max_chars else s
                    if len(buffer) >= min_chars:
                        passages.append(
                            {
                                "text": buffer,
                                "document_name": record.document_name,
                                "page_number": page.page_number,
                                "doc_id": record.doc_id,
                            }
                        )

                if len(passages) >= max_passages:
                    return passages

        return passages
