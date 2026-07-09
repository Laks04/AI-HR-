"""
Structured JSON logging. Never logs full resume/PII bodies, only
lengths/hashes/session ids, so logs are safe to ship to any aggregator.
"""
import hashlib
import logging
import sys

import structlog

from app.config import get_settings


def configure_logging() -> None:
    settings = get_settings()
    logging.basicConfig(
        format="%(message)s",
        stream=sys.stdout,
        level=getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO),
    )
    structlog.configure(
        processors=[
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.add_log_level,
            structlog.processors.StackInfoRenderer(),
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(
            getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO)
        ),
        cache_logger_on_first_use=True,
    )


def get_logger(name: str):
    return structlog.get_logger(name)


def safe_hash(text: str) -> str:
    """One-way fingerprint for logging without exposing content (e.g. resume text)."""
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()[:16]
