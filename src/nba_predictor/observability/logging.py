from __future__ import annotations

import json
import logging
import os
import sys
import uuid
from datetime import UTC, datetime

try:
    from fleet_logging import configure_logging
except ImportError:  # private package; the Docker images do not install it
    configure_logging = None

SERVICE = "nba-predictor"
SCHEMA_VERSION = 1


class _JsonFormatter(logging.Formatter):
    """One JSON object per record, with the logging pack's required fields."""

    def __init__(self) -> None:
        super().__init__()
        self._run_id = os.getenv("RUN_ID") or uuid.uuid4().hex

    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "schema_version": SCHEMA_VERSION,
            "ts": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname,
            "service": SERVICE,
            "event": record.name,
            "msg": record.getMessage(),
            "run_id": self._run_id,
        }
        if record.exc_info:
            entry["exc"] = self.formatException(record.exc_info)
        return json.dumps(entry)


def _stdlib_json(level: int) -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(_JsonFormatter())
    logging.basicConfig(level=level, handlers=[handler], force=True)
    logging.getLogger(__name__).warning("fleet_logging not installed; using stdlib JSON logging")


def setup() -> None:
    """
    Set up logging. Use fleet_logging when it is installed, else stdlib JSON logging.

    LOG_LEVEL sets the level (default INFO). Both paths write one JSON line per
    record, so there is no pretty console mode.
    """
    level_name = os.getenv("LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)
    if configure_logging is None:
        _stdlib_json(level)
        return
    configure_logging(SERVICE, level=level)
