"""Logging configuration: one handler, every line tagged with the request id."""

from __future__ import annotations

import logging
import os
import sys

from app.request_context import current_request_id

_FORMAT = "%(asctime)s | %(levelname)-7s | %(request_id)s | %(name)s | %(message)s"


class RequestIdFilter(logging.Filter):
    """Adds ``record.request_id`` so the formatter can print it."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = current_request_id()
        return True


def configure_logging(level: str | None = None) -> None:
    """Install a single stdout handler on the root logger (idempotent)."""
    level_name = (level or os.getenv("LOG_LEVEL", "INFO")).upper()
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter(_FORMAT))
    handler.addFilter(RequestIdFilter())

    root = logging.getLogger()
    for existing in list(root.handlers):
        if getattr(existing, "_agent_handler", False):
            root.removeHandler(existing)
    handler._agent_handler = True  # type: ignore[attr-defined]
    root.addHandler(handler)
    root.setLevel(level_name)

    # Third-party clients are noisy at INFO (one line per HTTP request).
    for noisy in ("httpx", "httpcore", "primp"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
