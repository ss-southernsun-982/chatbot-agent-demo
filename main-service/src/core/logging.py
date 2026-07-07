"""Structured JSON logging utility."""

import json
import logging
import sys
from datetime import UTC, datetime
from typing import Any

from src.core.config import settings


class JSONFormatter(logging.Formatter):
    """Emit log records as single-line JSON objects."""

    def format(self, record: logging.LogRecord) -> str:
        log: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            log["exception"] = self.formatException(record.exc_info)
        for key in ("trace_id", "session_id", "doc_id"):
            val = getattr(record, key, None)
            if val is not None:
                log[key] = val
        return json.dumps(log, ensure_ascii=False)


def get_logger(name: str) -> logging.Logger:
    """Return a logger configured with JSON output to stdout."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(JSONFormatter())
        logger.addHandler(handler)
        logger.setLevel(settings.log_level)
    return logger
