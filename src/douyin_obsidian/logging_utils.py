"""Logging that is useful for operations without retaining browser secrets."""

from __future__ import annotations

import logging
import re
from logging.handlers import TimedRotatingFileHandler
from pathlib import Path


_HEADER_SECRET = re.compile(r"(?im)\b(cookie|authorization)\b\s*[:=]\s*[^\r\n]*")
_SECRET = re.compile(
    r"(?i)\b(token|sessionid|sid_guard)\b\s*[:=]\s*(?:Bearer\s+)?([^\s;,]+)"
)
_URL = re.compile(r"(?i)\b(?:https?|file)://[^\s]+")
_WINDOWS_PATH = re.compile(r"(?i)(?:[a-z]:\\|\\+)[^\s,;]+")


class _RedactFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        redacted = _HEADER_SECRET.sub(
            lambda match: f"{match.group(1)}=[REDACTED]", message
        )
        redacted = _SECRET.sub(lambda match: f"{match.group(1)}=[REDACTED]", redacted)
        redacted = _URL.sub("[REDACTED_URL]", redacted)
        record.msg = _WINDOWS_PATH.sub("[REDACTED_PATH]", redacted)
        record.args = ()
        return True


def configure_logging(logs_dir: Path, retention_days: int) -> logging.Logger:
    """Return the dedicated sync logger with secret values redacted at every sink."""
    logs_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("douyin_obsidian")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for old_handler in logger.handlers[:]:
        logger.removeHandler(old_handler)
        old_handler.close()
    redaction = _RedactFilter()
    handler = TimedRotatingFileHandler(
        logs_dir / "sync.log", when="midnight", backupCount=retention_days, encoding="utf-8"
    )
    handler.addFilter(redaction)
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)
    console = logging.StreamHandler()
    console.addFilter(redaction)
    console.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
    logger.addHandler(console)
    return logger
