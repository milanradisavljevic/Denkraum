"""Telegram runtime bootstrap for the Denkraum bot."""

from __future__ import annotations

from dataclasses import dataclass
import logging

from telegram import Update
from telegram.ext import Application, ApplicationBuilder

from denkraum.bot.handlers import TelegramHandlers
from denkraum.config import Settings
from denkraum.memory.repository import MemoryRepository

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class BotReadiness:
    """Small status object returned during runtime startup."""

    ready: bool
    message: str


@dataclass(slots=True)
class TelegramBotService:
    """Build and run the Telegram polling runtime."""

    settings: Settings
    memory_store: MemoryRepository

    def bootstrap(self) -> BotReadiness:
        """Validate configuration and runtime dependencies before long polling."""

        missing = self.settings.missing_bot_configuration()
        if missing:
            return BotReadiness(
                ready=False,
                message=f"Missing Telegram configuration: {', '.join(missing)}",
            )

        try:  # pragma: no cover - import guard for incomplete environments
            import telegram  # noqa: F401
        except ImportError:  # pragma: no cover - import guard for incomplete environments
            return BotReadiness(
                ready=False,
                message="python-telegram-bot is not installed yet; install dependencies to continue.",
            )

        return BotReadiness(
            ready=True,
            message="Telegram dependencies detected; the bot is ready for long polling.",
        )

    def create_application(self) -> Application:
        """Build the python-telegram-bot application and register handlers."""

        handlers = TelegramHandlers(settings=self.settings, memory_store=self.memory_store)
        application = (
            ApplicationBuilder()
            .token(self.settings.telegram_bot_token)
            .post_init(handlers.post_init)
            .build()
        )
        handlers.register(application)
        return application

    def run_polling(self) -> None:
        """Start Telegram long polling using the async python-telegram-bot runtime."""

        application = self.create_application()
        logger.info(
            "Starting Denkraum polling for allowed Telegram user %s",
            self.settings.telegram_allowed_user_id,
        )
        application.run_polling(
            allowed_updates=Update.ALL_TYPES,
            poll_interval=self.settings.telegram_poll_interval_seconds,
        )
