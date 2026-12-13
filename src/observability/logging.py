from __future__ import annotations

import logging
import os

try:
    from fleet_logging import configure_logging
except ImportError:  # private package; the Docker images do not install it
    configure_logging = None


def setup() -> None:
    """
    Set up logging. Use fleet_logging when it is installed, else stdlib logging.

    LOG_LEVEL sets the level (default INFO). fleet_logging always writes one JSON
    line per record, so there is no pretty console mode.
    """
    level_name = os.getenv("LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)
    if configure_logging is None:
        logging.basicConfig(
            level=level, format="%(asctime)s %(levelname)s %(name)s %(message)s", force=True
        )
        logging.getLogger(__name__).warning("fleet_logging not installed; using stdlib logging")
        return
    configure_logging("nba-predictor", level=level)
