"""Centralized logging configuration with sensitive-data redaction."""

from __future__ import annotations

import logging
import re
from typing import Optional

# Patterns redacted automatically before any log message leaves the process.
_REDACTION_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    # OpenAI-style secret keys
    (re.compile(r"\bsk-[A-Za-z0-9_\-]{12,}\b"), "[REDACTED_API_KEY]"),
    # Google API keys
    (re.compile(r"\bAIza[0-9A-Za-z_\-]{20,}\b"), "[REDACTED_API_KEY]"),
    # Indian mobile numbers with optional +91 / 91 prefix
    (re.compile(r"(?:\+?91[\s\-]?)?[6-9]\d{4}[\s\-]?\d{5}\b"), "[REDACTED_PHONE]"),
)

_CONFIGURED = False


def redact_sensitive_text(text: str) -> str:
    """Redact API keys and phone numbers from free-form text."""
    sanitized = str(text)
    for pattern, replacement in _REDACTION_PATTERNS:
        sanitized = pattern.sub(replacement, sanitized)
    return sanitized


class SensitiveDataFilter(logging.Filter):
    """Logging filter that strips API keys and phone numbers from records."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            rendered = record.getMessage()
            sanitized = redact_sensitive_text(rendered)
            if sanitized != rendered:
                record.msg = sanitized
                record.args = ()
        except Exception:
            # Never break application flow due to log sanitization.
            record.msg = "[LOG_FORMATTING_ERROR]"
            record.args = ()
        return True


def setup_logging(level: str = "INFO") -> logging.Logger:
    """Configure root-level application logging once and return the app logger."""
    global _CONFIGURED

    log_level = getattr(logging, level.upper(), logging.INFO)
    app_logger = logging.getLogger("medibook")
    app_logger.setLevel(log_level)

    if not _CONFIGURED:
        handler = logging.StreamHandler()
        handler.setLevel(log_level)
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        handler.addFilter(SensitiveDataFilter())
        app_logger.addHandler(handler)
        app_logger.propagate = False
        _CONFIGURED = True
    else:
        app_logger.setLevel(log_level)
        for handler in app_logger.handlers:
            handler.setLevel(log_level)

    return app_logger


def get_logger(name: Optional[str] = None) -> logging.Logger:
    """Return a child logger under the 'medibook' namespace."""
    if not _CONFIGURED:
        setup_logging()
    if name:
        return logging.getLogger(f"medibook.{name}")
    return logging.getLogger("medibook")
