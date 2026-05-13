"""Application entrypoint for the Denkraum v1 runtime."""

from __future__ import annotations

import argparse
import json
import logging
from typing import Sequence

from denkraum.bot.telegram_bot import TelegramBotService
from denkraum.config import get_settings
from denkraum.logging_setup import setup_logging
from denkraum.memory.sqlite_store import SQLiteMemoryStore

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser for local runtime operations."""

    parser = argparse.ArgumentParser(description="Denkraum reflective Telegram companion")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate configuration and print a sanitized summary.",
    )
    return parser


def run(argv: Sequence[str] | None = None) -> int:
    """Initialize the runtime and start long polling when configured."""

    args = build_parser().parse_args(argv)
    settings = get_settings()
    setup_logging(settings.log_level)
    settings.prepare_runtime_dirs()

    if args.check:
        print(json.dumps(settings.safe_summary(), indent=2, sort_keys=True))
        return 0

    store = SQLiteMemoryStore(settings.database_path)
    store.initialize()

    telegram_service = TelegramBotService(settings=settings, memory_store=store)
    readiness = telegram_service.bootstrap()
    if not readiness.ready:
        logger.error("Telegram readiness failed: %s", readiness.message)
        return 1

    logger.info("Denkraum bot starting")
    logger.info("Telegram readiness: %s", readiness.message)
    telegram_service.run_polling()
    return 0


def main() -> None:
    """Console script entrypoint."""

    raise SystemExit(run())
