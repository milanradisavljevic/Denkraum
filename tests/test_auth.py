from __future__ import annotations

from denkraum.bot.auth import evaluate_user_access
from denkraum.config import Settings


def test_authorized_user_is_allowed():
    settings = Settings(
        telegram_bot_token="token",
        telegram_allowed_user_id=42,
        telegram_reject_unauthorized=False,
    )

    decision = evaluate_user_access(user_id=42, settings=settings)

    assert decision.is_authorized is True
    assert decision.should_reject is False


def test_unauthorized_user_is_rejected_when_configured():
    settings = Settings(
        telegram_bot_token="token",
        telegram_allowed_user_id=42,
        telegram_reject_unauthorized=True,
    )

    decision = evaluate_user_access(user_id=7, settings=settings)

    assert decision.is_authorized is False
    assert decision.should_reject is True
