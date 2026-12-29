"""Structured logging setup for the Financial Document Analysis System."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

_CONFIGURED = False


def get_logger(name: str, log_level: str = "INFO", log_file: Path | None = None) -> logging.Logger:
    """Return a configured logger with consistent formatting."""
    global _CONFIGURED
    root_logger = logging.getLogger("financial_analysis")

    if not _CONFIGURED:
        level = getattr(logging, log_level.upper(), logging.INFO)
        root_logger.setLevel(level)
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

        stream_handler = logging.StreamHandler(sys.stdout)
        stream_handler.setFormatter(formatter)
        root_logger.addHandler(stream_handler)

        if log_file is not None:
            try:
                log_file.parent.mkdir(parents=True, exist_ok=True)
                file_handler = logging.FileHandler(log_file, encoding="utf-8")
                file_handler.setFormatter(formatter)
                root_logger.addHandler(file_handler)
            except OSError:
                # Non-fatal if log file cannot be opened
                pass

        root_logger.propagate = False
        _CONFIGURED = True

    if name.startswith("financial_analysis"):
        return logging.getLogger(name)
    return logging.getLogger(f"financial_analysis.{name}")
