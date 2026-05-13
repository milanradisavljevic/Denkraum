from __future__ import annotations

from datetime import UTC, datetime

import pytest

from denkraum.conversation.models import ConversationSession, RawUserMessage, ReflectionDraft, SessionState
from denkraum.conversation.modes import ConversationMode, PhilosophicalLens
from denkraum.insights.dialectical_mirror import DialecticalMirrorService
from denkraum.llm.base import BaseLLMAdapter, LLMRequest, LLMResponse
from denkraum.memory.sqlite_store import SQLiteMemoryStore


class ErrorAdapter(BaseLLMAdapter):
    def __init__(self) -> None:
        super().__init__(provider_name="glm", model="glm-4.5")

    async def generate(self, request: LLMRequest) -> LLMResponse:
        return self.error_response(error="glm returned HTTP 400: model not found")


@pytest.mark.asyncio
async def test_mirror_service_surfaces_provider_errors(tmp_path):
    store = SQLiteMemoryStore(tmp_path / "denkraum.db")
    store.initialize()
    service = DialecticalMirrorService(adapter=ErrorAdapter(), repository=store)
    now = datetime(2026, 3, 17, 10, 0, tzinfo=UTC)
    session = ConversationSession(
        user_id=1,
        mode=ConversationMode.DEEP,
        lens=PhilosophicalLens.NEUTRAL,
        state=SessionState.REFLECTING,
        started_at=now,
        updated_at=now,
        reflection_draft=ReflectionDraft(created_at=now, updated_at=now),
    )
    session.raw_user_messages.extend(
        [
            RawUserMessage(text="I am stuck between desire and consequence.", created_at=now),
            RawUserMessage(text="Delay makes it worse.", created_at=now),
            RawUserMessage(
                text="I keep hoping the pressure, fear, and conflict will disappear if I wait instead of choosing.",
                created_at=now,
            ),
        ]
    )

    result = await service.generate_for_session(session)

    assert result.ok is False
    assert "Model error" in result.text
    assert "model not found" in result.text
