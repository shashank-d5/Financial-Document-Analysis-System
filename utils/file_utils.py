"""File handling, hashing, persistence, and document registry utilities."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from models.financial_schemas import DocumentRecord


def compute_bytes_sha256(content: bytes) -> str:
    """Compute SHA-256 hex digest for raw file bytes."""
    return hashlib.sha256(content).hexdigest()


def compute_file_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest for a file on disk."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def sanitize_filename(filename: str) -> str:
    """Sanitize an uploaded filename to prevent path traversal and unsafe characters."""
    name = Path(filename).name
    stem = Path(name).stem
    suffix = Path(name).suffix.lower()
    safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._-") or "document"
    safe_suffix = re.sub(r"[^a-z0-9.]", "", suffix)
    return f"{safe_stem[:80]}{safe_suffix}"


def save_uploaded_bytes(content: bytes, filename: str, uploads_dir: Path, doc_id: str) -> Path:
    """Persist uploaded file bytes safely under uploads_dir prefixed by doc_id."""
    uploads_dir.mkdir(parents=True, exist_ok=True)
    safe_name = sanitize_filename(filename)
    destination = uploads_dir / f"{doc_id}_{safe_name}"
    destination.write_bytes(content)
    return destination


def remove_file_safely(file_path: Path) -> bool:
    """Delete a file if it exists, returning True if deleted."""
    try:
        if file_path.exists() and file_path.is_file():
            file_path.unlink()
            return True
    except OSError:
        return False
    return False


def load_registry(registry_path: Path) -> dict[str, DocumentRecord]:
    """Load the document registry JSON into a dict keyed by doc_id."""
    if not registry_path.exists():
        return {}
    try:
        raw = json.loads(registry_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return {}
        return {doc_id: DocumentRecord.model_validate(item) for doc_id, item in raw.items()}
    except (OSError, ValueError, TypeError):
        return {}


def save_registry(registry: dict[str, DocumentRecord], registry_path: Path) -> None:
    """Persist the document registry dict atomically to JSON."""
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {doc_id: rec.model_dump(mode="json") for doc_id, rec in registry.items()}
    temp_path = registry_path.with_suffix(".tmp")
    temp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temp_path.replace(registry_path)
