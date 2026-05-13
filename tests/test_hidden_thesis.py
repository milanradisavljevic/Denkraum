from __future__ import annotations

from datetime import UTC, datetime

import pytest

from denkraum.conversation.models import ConversationSession, RawUserMessage, SessionState
from denkraum.conversation.modes import ConversationMode, PhilosophicalLens
from denkraum.insights.hidden_thesis import HiddenThesisService, should_attempt_hidden_thesis
from denkraum.llm.mock_adapter import MockAdapter
from denkraum.memory.sqlite_store import SQLiteMemoryStore


def _deep_session(*messages: str) -> ConversationSession:
    now = datetime(2026, 3, 17, 10, 0, tzinfo=UTC)
    session = ConversationSession(
        user_id=7,
        mode=ConversationMode.DEEP,
        lens=PhilosophicalLens.SKEPTICAL,
        state=SessionState.REFLECTING,
        started_at=now,
        updated_at=now,
    )
    for index, text in enumerate(messages):
        session.raw_user_messages.append(
            RawUserMessage(text=text, created_at=now.replace(minute=now.minute + index))
        )
    session.has_saveable_reflection_draft = len(messages) >= 2
    session.last_user_message_at = session.raw_user_messages[-1].created_at if messages else None
    return session


@pytest.mark.asyncio
async def test_hidden_thesis_service_prefers_structured_llm_output(tmp_path):
    store = SQLiteMemoryStore(tmp_path / "denkraum.db")
    store.initialize()
    adapter = MockAdapter(
        model="mock-v1",
        canned_text=(
            '{"hidden_thesis":"You are preserving approval more than honesty.",'
            '"final_insight":"The social cost is driving the delay."}'
        ),
    )
    service = HiddenThesisService(adapter=adapter, repository=store)
    session = _deep_session(
        "I keep saying I need more time before the conversation.",
        "Really I am afraid of disappointing people if I speak plainly.",
        "Part of me already knows the delay is about the social cost, not missing information.",
    )

    result = await service.detect_for_session(session)

    assert result.should_surface is True
    assert result.source == "llm+heuristic"
    assert session.reflection_draft is not None
    assert session.reflection_draft.hidden_thesis == "You are preserving approval more than honesty."
    assert session.persistent_session_id is not None


@pytest.mark.asyncio
async def test_hidden_thesis_service_recovers_gracefully_with_heuristics():
    adapter = MockAdapter(model="mock-v1")
    service = HiddenThesisService(adapter=adapter, repository=None)
    session = _deep_session(
        "I keep calling it uncertainty.",
        "But really I am delaying the decision because I do not want the consequence.",
        "The longer I wait, the more I pretend the issue is confusion rather than cost.",
    )

    result = await service.detect_for_session(session)

    assert result.should_surface is True
    assert result.source in {"heuristic", "llm_recovered+heuristic"}
    assert result.thesis is not None
    assert "clear choice" in result.thesis or "Delay is functioning" in result.thesis


@pytest.mark.asyncio
async def test_hidden_thesis_service_requires_enough_material():
    adapter = MockAdapter(model="mock-v1")
    service = HiddenThesisService(adapter=adapter, repository=None)
    session = _deep_session("I need to think.")

    result = await service.detect_for_session(session)

    assert should_attempt_hidden_thesis(session) is False
    assert result.should_surface is False
    assert result.error == "insufficient_material"
