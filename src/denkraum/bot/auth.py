"""Single-user access checks for the private Denkraum bot."""

from __future__ import annotations

from dataclasses import dataclass

from telegram import Update

from denkraum.config import Settings


@dataclass(frozen=True, slots=True)
class AuthorizationDecision:
    """Authorization result for a Telegram update."""

    is_authorized: bool
    should_reject: bool


def get_effective_user_id(update: Update) -> int | None:
    """Extract the Telegram user id from an update."""

    user = update.effective_user
    return user.id if user is not None else None


def evaluate_user_access(user_id: int | None, settings: Settings) -> AuthorizationDecision:
    """Return whether the Telegram user may interact with the bot."""

    is_authorized = (
        user_id is not None
        and settings.telegram_allowed_user_id is not None
        and user_id == settings.telegram_allowed_user_id
    )
    return AuthorizationDecision(
        is_authorized=is_authorized,
        should_reject=not is_authorized and settings.telegram_reject_unauthorized,
    )


def is_authorized_user(user_id: int | None, settings: Settings) -> bool:
    """Return whether the Telegram user is allowed to talk to the bot."""

    return evaluate_user_access(user_id=user_id, settings=settings).is_authorized
