"""Document management UI: upload, duplicate checks, status display, delete, and index rebuild."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import streamlit as st

from models.financial_schemas import DocumentRecord, DocumentStatus
from ui.components import render_page_header, status_badge_html
from utils.helpers import format_bytes


def render_document_manager(
    registry: dict[str, DocumentRecord],
    sample_file_path: Path | None,
    on_upload_files: Callable[[list[tuple[str, bytes]]], list[DocumentRecord]],
    on_delete_document: Callable[[str], None],
    on_rebuild_index: Callable[[], int],
    chunk_size: int,
    chunk_overlap: int,
) -> tuple[int, int]:
    """Render document upload, library table, deletion, and index controls.

    Returns potentially updated (chunk_size, chunk_overlap).
    """
    render_page_header(
        "Document Management",
        "Upload PDF, DOCX, or TXT financial reports. Files are validated, cleaned, chunked, and indexed in FAISS.",
    )

    with st.expander("Chunking Settings", expanded=False):
        c1, c2 = st.columns(2)
        with c1:
            new_chunk_size = st.number_input(
                "Chunk Size (characters)", min_value=250, max_value=4000, value=int(chunk_size), step=50
            )
        with c2:
            new_overlap = st.number_input(
                "Chunk Overlap (characters)",
                min_value=0,
                max_value=int(new_chunk_size) - 50,
                value=min(int(chunk_overlap), int(new_chunk_size) - 50),
                step=25,
            )
        if new_chunk_size != chunk_size or new_overlap != chunk_overlap:
            st.caption("Click **Rebuild Vector Index** below to apply updated chunk settings to existing documents.")

    st.markdown('<div class="fi-section-title">Upload Financial Documents</div>', unsafe_allow_html=True)
    uploaded_files = st.file_uploader(
        "Select one or more files (PDF, DOCX, TXT)",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True,
        help="Duplicate files (by SHA-256 hash) are detected automatically. Scanned PDFs are flagged as OCR required.",
    )

    col_btn1, col_btn2, col_btn3 = st.columns([1.2, 1.3, 1.2])
    with col_btn1:
        process_clicked = st.button("Process & Index Uploaded Files", type="primary", use_container_width=True)
    with col_btn2:
        sample_available = sample_file_path is not None and sample_file_path.exists()
        load_sample_clicked = st.button(
            "Load Sample Report (Acme FY2025)",
            disabled=not sample_available,
            use_container_width=True,
            help="Loads the included synthetic, redistributable annual financial report for testing.",
        )
    with col_btn3:
        rebuild_clicked = st.button("Rebuild Vector Index", use_container_width=True)

    if process_clicked:
        if not uploaded_files:
            st.warning("Please select at least one file before clicking Process & Index.")
        else:
            payload = [(f.name, f.getvalue()) for f in uploaded_files]
            with st.spinner("Extracting text, chunking, generating embeddings, and updating FAISS index..."):
                results = on_upload_files(payload)
            _show_ingestion_feedback(results)

    if load_sample_clicked and sample_file_path is not None and sample_file_path.exists():
        with st.spinner("Loading and indexing sample financial report..."):
            results = on_upload_files([(sample_file_path.name, sample_file_path.read_bytes())])
        _show_ingestion_feedback(results)

    if rebuild_clicked:
        with st.spinner("Rebuilding FAISS vector index from all stored documents..."):
            total_chunks = on_rebuild_index()
        st.success(f"Vector index rebuilt successfully — {total_chunks} chunk(s) indexed.")

    # Upload history / feedback from current action
    st.markdown('<div class="fi-section-title">Uploaded Document Library</div>', unsafe_allow_html=True)
    if not registry:
        st.info("No documents uploaded yet.")
        return int(new_chunk_size), int(new_overlap)

    for doc_id, rec in list(registry.items()):
        with st.container(border=True):
            cols = st.columns([3.2, 1.3, 1.0, 1.0, 1.0, 0.9])
            with cols[0]:
                st.markdown(f"**{rec.document_name}**")
                st.caption(f"ID: `{rec.doc_id}` • Size: {format_bytes(rec.file_size_bytes)}")
            with cols[1]:
                st.markdown(status_badge_html(rec.status), unsafe_allow_html=True)
            with cols[2]:
                st.caption("Pages")
                st.markdown(f"**{rec.page_count}**")
            with cols[3]:
                st.caption("Chunks")
                st.markdown(f"**{rec.chunk_count}**")
            with cols[4]:
                st.caption("Chars")
                st.markdown(f"**{rec.char_count:,}**")
            with cols[5]:
                if st.button("Remove", key=f"del_{doc_id}", use_container_width=True):
                    with st.spinner(f"Removing '{rec.document_name}' and rebuilding index..."):
                        on_delete_document(doc_id)
                    st.rerun()

            if rec.message:
                if rec.status in {DocumentStatus.OCR_REQUIRED, DocumentStatus.EMPTY}:
                    st.warning(rec.message)
                elif rec.status in {DocumentStatus.ERROR, DocumentStatus.UNSUPPORTED}:
                    st.error(rec.message)
                else:
                    st.caption(rec.message)

    return int(new_chunk_size), int(new_overlap)


def _show_ingestion_feedback(results: list[DocumentRecord]) -> None:
    """Display concise per-file status messages after an upload batch."""
    for rec in results:
        if rec.status == DocumentStatus.PROCESSED:
            st.success(f"**{rec.document_name}**: Indexed {rec.page_count} page(s) into {rec.chunk_count} chunk(s).")
        elif rec.status == DocumentStatus.DUPLICATE:
            st.info(f"**{rec.document_name}**: {rec.message}")
        elif rec.status == DocumentStatus.OCR_REQUIRED:
            st.warning(f"**{rec.document_name}**: {rec.message}")
        else:
            st.error(f"**{rec.document_name}**: {rec.message}")
