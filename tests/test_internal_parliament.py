from __future__ import annotations

from datetime import UTC, datetime

import pytest

from denkraum.conversation.models import ConversationSession, RawUserMessage, ReflectionDraft, SessionState
from denkraum.conversation.modes import ConversationMode, PhilosophicalLens
from denkraum.insights.internal_parliament import (
    InternalParliamentService,
    can_generate_parliament_from_session,
    fallback_internal_parliament,
)
from denkraum.llm.mock_adapter import MockAdapter
from denkraum.memory.models import JournalEntry
from denkraum.memory.sqlite_store import SQLiteMemoryStore


def _session() -> ConversationSession:
    now = datetime(2026, 3, 17, 9, 0, tzinfo=UTC)
    session = ConversationSession(
        user_id=7,
        mode=ConversationMode.DEEP,
        lens=PhilosophicalLens.SKEPTICAL,
        state=SessionState.REFLECTING,
        started_at=now,
        updated_at=now,
    )
    session.raw_user_messages.extend(
        [
            RawUserMessage(
                text="I keep delaying one conversation because I do not want to disappoint anyone.",
                created_at=now,
            ),
            RawUserMessage(
                text="Part of me wants honesty, part of me just wants the pressure to stop.",
                created_at=now,
            ),
            RawUserMessage(
                text="The longer I wait, the more the pressure rises and the more I rationalize the delay.",
                created_at=now,
            ),
        ]
    )
    session.reflection_draft = ReflectionDraft(created_at=now, updated_at=now)
    return session


@pytest.mark.asyncio
async def test_internal_parliament_parses_structured_output_and_formats_cleanly(tmp_path):
    store = SQLiteMemoryStore(tmp_path / "denkraum.db")
    store.initialize()
    adapter = MockAdapter(
        model="mock-v1",
        canned_text=(
            "{"
            '"voices":['
            '{"label":"The loyalist","wants":"to avoid betrayal and keep the bond intact","fears":"being the one who disappoints","decision":"soften the truth and preserve the relationship"},'
            '{"label":"The honest one","wants":"a cleaner account of what is already true","fears":"drifting further into self-distortion","decision":"say the difficult thing directly"},'
            '{"label":"The exhausted one","wants":"the pressure to stop","fears":"another prolonged emotional drain","decision":"choose the path of least friction tonight"}'
            '],'
            '"deciding_question":"Which voice can carry consequence without narrowing reality?"'
            "}"
        ),
    )
    service = InternalParliamentService(adapter=adapter, repository=store)
    session = _session()

    result = await service.generate_for_session(session)
    rendered = result.render_text()

    assert result.recovered is False
    assert len(result.voices) == 3
    assert "Internal Parliament" in rendered
    assert "The loyalist" in rendered
    assert "Which voice should decide tomorrow?" in rendered


@pytest.mark.asyncio
async def test_internal_parliament_falls_back_to_heuristics():
    service = InternalParliamentService(adapter=MockAdapter(model="mock-v1"), repository=None)
    session = _session()

    result = await service.generate_for_session(session)

    assert result.recovered is True
    assert len(result.voices) >= 2
    assert any(voice.label == "The avoidant one" for voice in result.voices)


def test_internal_parliament_handles_thin_material():
    session = ConversationSession(
        user_id=1,
        mode=ConversationMode.DEEP,
        lens=PhilosophicalLens.NEUTRAL,
        state=SessionState.CAPTURING,
    )
    session.raw_user_messages.append(RawUserMessage(text="I need to think."))

    assert can_generate_parliament_from_session(session) is False

    fallback = fallback_internal_parliament("I am tired and keep delaying.")
    assert len(fallback.voices) >= 2
    assert fallback.deciding_question


@pytest.mark.asyncio
async def test_internal_parliament_can_use_saved_entry():
    entry = JournalEntry(
        entry_id=5,
        session_id=5,
        user_id=7,
        mode="deep",
        lens="skeptical",
        body="I keep delaying honesty because I do not want the consequence.",
        summary="Delay keeps standing in for protection.",
        hidden_thesis="I want honesty without the social cost.",
        created_at=datetime(2026, 3, 17, 9, 0, tzinfo=UTC),
        updated_at=datetime(2026, 3, 17, 9, 0, tzinfo=UTC),
    )
    service = InternalParliamentService(adapter=MockAdapter(model="mock-v1"), repository=None)

    result = await service.generate_for_entry(entry)

    assert result.voices
    assert result.render_text().startswith("Internal Parliament")
