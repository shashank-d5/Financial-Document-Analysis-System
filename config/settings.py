"""Centralized application settings loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

# Resolve project root reliably regardless of working directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Load .env once if present (does not override explicitly set environment variables)
load_dotenv(PROJECT_ROOT / ".env", override=False)


def _get_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _get_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError:
        return default


@dataclass
class Settings:
    """Typed runtime configuration for the entire application."""

    # Paths
    project_root: Path = PROJECT_ROOT
    data_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data")
    uploads_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "uploads")
    index_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "faiss_index")
    registry_path: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "registry.json")
    sample_data_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "sample_data")
    logs_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "logs")

    # LLM configuration
    llm_provider: str = field(default_factory=lambda: os.getenv("LLM_PROVIDER", "groq").strip().lower())
    llm_temperature: float = field(default_factory=lambda: _get_float("LLM_TEMPERATURE", 0.1))
    llm_max_tokens: int = field(default_factory=lambda: _get_int("LLM_MAX_TOKENS", 1536))

    groq_api_key: str = field(default_factory=lambda: os.getenv("GROQ_API_KEY", "").strip())
    groq_model: str = field(default_factory=lambda: os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile").strip())

    openai_api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", "").strip())
    openai_base_url: str = field(default_factory=lambda: os.getenv("OPENAI_BASE_URL", "").strip())
    openai_model: str = field(default_factory=lambda: os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip())

    # Model configuration (CPU-compatible by default)
    embedding_model: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2").strip()
    )
    sentiment_model: str = field(
        default_factory=lambda: os.getenv("SENTIMENT_MODEL", "ProsusAI/finbert").strip()
    )
    device: str = field(default_factory=lambda: os.getenv("DEVICE", "cpu").strip().lower())

    # Chunking & Retrieval
    chunk_size: int = field(default_factory=lambda: _get_int("CHUNK_SIZE", 1000))
    chunk_overlap: int = field(default_factory=lambda: _get_int("CHUNK_OVERLAP", 200))
    top_k: int = field(default_factory=lambda: _get_int("TOP_K", 4))
    min_similarity_score: float = field(default_factory=lambda: _get_float("MIN_SIMILARITY_SCORE", 0.15))

    # Ingestion limits
    max_file_size_mb: int = field(default_factory=lambda: _get_int("MAX_FILE_SIZE_MB", 25))
    min_chars_per_page: int = field(default_factory=lambda: _get_int("MIN_CHARS_PER_PAGE", 30))
    supported_extensions: tuple[str, ...] = (".pdf", ".docx", ".txt")

    # Sentiment batching
    sentiment_batch_size: int = 16
    sentiment_max_length: int = 512

    # Logging
    log_level: str = field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO").strip().upper())

    def ensure_directories(self) -> None:
        """Create required runtime directories if they do not exist."""
        for directory in (self.data_dir, self.uploads_dir, self.index_dir, self.logs_dir):
            directory.mkdir(parents=True, exist_ok=True)


_settings_instance: Settings | None = None


def get_settings(reload: bool = False) -> Settings:
    """Return the singleton Settings instance, optionally reloading from env."""
    global _settings_instance
    if _settings_instance is None or reload:
        load_dotenv(PROJECT_ROOT / ".env", override=False)
        _settings_instance = Settings()
        _settings_instance.ensure_directories()
    return _settings_instance
