"""One structured JSON log line per request, written to stdout."""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone

_logger = logging.getLogger("gateway.access")


def setup_logging() -> None:
    if _logger.handlers:
        return
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(message)s"))
    _logger.addHandler(handler)
    _logger.setLevel(logging.INFO)
    _logger.propagate = False


def log_request(fields: dict) -> None:
    record = {"ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"), **fields}
    _logger.info(json.dumps(record, separators=(",", ":"), default=str))


_error_logger = logging.getLogger("gateway.error")


def log_exception(request_id: str) -> None:
    """Log an unexpected exception (with traceback) server-side only."""
    _error_logger.exception("unhandled error request_id=%s", request_id)
