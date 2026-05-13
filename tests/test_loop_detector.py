from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from denkraum.conversation.models import ConversationSession, RawUserMessage, ReflectionDraft, SessionState
from denkraum.conversation.modes import ConversationMode, PhilosophicalLens
from denkraum.insights.loop_detector import LoopDetectorService
from denkraum.llm.mock_adapter import MockAdapter
from denkraum.memory.models import JournalEntry
from denkraum.memory.sqlite_store import SQLiteMemoryStore


def _store_entry(
    store: SQLiteMemoryStore,
    *,
    user_id: int,
    created_at: datetime,
    message: str,
    summary: str,
    hidden_thesis: str,
    insight_text: str,
) -> JournalEntry:
    session = ConversationSession(
        user_id=user_id,
        mode=ConversationMode.DEEP,
        lens=PhilosophicalLens.SKEPTICAL,
        state=SessionState.COMPLETED,
        started_at=created_at,
        updated_at=created_at,
        completed_at=created_at,
        has_saveable_reflection_draft=True,
    )
    session.raw_user_messages.append(RawUserMessage(text=message, created_at=created_at))
    session.last_user_message_at = created_at
    session.reflection_draft = ReflectionDraft(
        summary=summary,
        hidden_thesis=hidden_thesis,
        insight_text=insight_text,
        created_at=created_at,
        updated_at=created_at,
    )
    return store.finalize_session(session)


@pytest.fixture
def seeded_loop_store(tmp_path: Path) -> SQLiteMemoryStore:
    store = SQLiteMemoryStore(tmp_path / "denkraum.db")
    store.initialize()
    base = datetime(2026, 3, 1, 8, 0, tzinfo=UTC)
    _store_entry(
        store,
        user_id=5,
        created_at=base,
        message="I keep avoiding the conversation.",
        summary="I keep avoiding the conversation.",
        hidden_thesis="Avoidance feels easier than clarity.",
        insight_text="Avoidance is buying short-term calm.",
    )
    _store_entry(
        store,
        user_id=5,
        created_at=base + timedelta(days=2),
        message="I postponed it again and told myself later would be better.",
        summary="I postponed it again.",
        hidden_thesis="Delay still feels easier than consequence.",
        insight_text="Delay is becoming a habit.",
    )
    _store_entry(
        store,
        user_id=5,
        created_at=base + timedelta(days=4),
        message="Now the pressure is spiking because the deadline is close.",
        summary="The pressure spiked.",
        hidden_thesis="Pressure is replacing the relief that delay bought.",
        insight_text="The deadline made the whole situation urgent.",
    )
    _store_entry(
        store,
        user_id=5,
        created_at=base + timedelta(days=6),
        message="I regret waiting this long.",
        summary="I regret waiting this long.",
        hidden_thesis="Regret arrives where action was deferred.",
        insight_text="I wish I had acted earlier.",
    )
    return store


@pytest.mark.asyncio
async def test_loop_detector_surfaces_meaningful_pattern_and_persists_tags(seeded_loop_store: SQLiteMemoryStore):
    service = LoopDetectorService(
        adapter=MockAdapter(
            model="mock-v1",
            canned_text="Delay keeps pretending to protect you, then returns as sharper pressure and regret.",
        ),
        repository=seeded_loop_store,
    )

    result = await service.detect_for_user(user_id=5)
    refreshed = seeded_loop_store.fetch_recent_entries(user_id=5, limit=10)

    assert result.surfaced is True
    assert result.loops
    assert result.loops[0].key == "avoidance_delay_pressure_regret"
    assert result.loops[0].description == (
        "Delay keeps pretending to protect you, then returns as sharper pressure and regret."
    )
    assert any("avoidance_delay_pressure_regret" in entry.loop_tags for entry in refreshed)


@pytest.mark.asyncio
async def test_loop_detector_suppresses_weak_patterns(tmp_path: Path):
    store = SQLiteMemoryStore(tmp_path / "denkraum.db")
    store.initialize()
    base = datetime(2026, 3, 1, 8, 0, tzinfo=UTC)
    _store_entry(
        store,
        user_id=9,
        created_at=base,
        message="Work felt busy.",
        summary="Work felt busy.",
        hidden_thesis="I was stretched.",
        insight_text="Nothing stable emerged.",
    )
    _store_entry(
        store,
        user_id=9,
        created_at=base + timedelta(days=1),
        message="I went for a walk and felt better.",
        summary="A better day.",
        hidden_thesis="Rest helped.",
        insight_text="No repeating structure was obvious.",
    )
    _store_entry(
        store,
        user_id=9,
        created_at=base + timedelta(days=2),
        message="Dinner with friends was nice.",
        summary="A social evening.",
        hidden_thesis="The week was mixed.",
        insight_text="Still no meaningful repetition.",
    )

    service = LoopDetectorService(adapter=MockAdapter(model="mock-v1"), repository=store)
    result = await service.detect_for_user(user_id=9)

    assert result.surfaced is False
    assert result.loops == ()
    assert "No meaningful recurring pattern" in result.render_text()


@pytest.mark.asyncio
async def test_loop_detector_requires_enough_history(tmp_path: Path):
    store = SQLiteMemoryStore(tmp_path / "denkraum.db")
    store.initialize()
    base = datetime(2026, 3, 1, 8, 0, tzinfo=UTC)
    _store_entry(
        store,
        user_id=3,
        created_at=base,
        message="I am still avoiding one message.",
        summary="Avoiding one message.",
        hidden_thesis="I do not want the reaction.",
        insight_text="The material is still too thin for a loop.",
    )

    service = LoopDetectorService(adapter=MockAdapter(model="mock-v1"), repository=store)
    result = await service.detect_for_user(user_id=3)

    assert result.surfaced is False
    assert result.error == "insufficient_history"
