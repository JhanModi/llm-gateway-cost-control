"""Structured JSON logging to stdout.

Every request produces exactly one `event: "request"` line. A few other events
(startup warnings, upstream auth failures) get their own lines.
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone

_logger = logging.getLogger("gateway")

_LEVELS = {
    "debug": logging.DEBUG,
    "info": logging.INFO,
    "warning": logging.WARNING,
    "error": logging.ERROR,
}


def setup_logging() -> None:
    if _logger.handlers:
        return
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(message)s"))
    _logger.addHandler(handler)
    _logger.setLevel(logging.INFO)
    _logger.propagate = False


def log_event(level: str, event: str, fields: dict) -> None:
    record = {
        "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        "level": level,
        "event": event,
        **fields,
    }
    _logger.log(_LEVELS[level], json.dumps(record, separators=(",", ":"), default=str))


def log_request(fields: dict) -> None:
    log_event("info", "request", fields)


def log_exception(request_id: str) -> None:
    """Log an unexpected exception (with traceback) server-side only."""
    _logger.exception(
        json.dumps({"level": "error", "event": "unhandled_exception", "request_id": request_id})
    )
