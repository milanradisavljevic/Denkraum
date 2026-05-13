"""Central logging setup for the Denkraum runtime."""

from __future__ import annotations

import logging


def setup_logging(level: str = "INFO") -> None:
    """Configure a simple, production-friendly logging format."""

    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
