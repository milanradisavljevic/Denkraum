from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from denkraum.conversation.models import ConversationSession, RawUserMessage, ReflectionDraft, SessionState
from denkraum.conversation.modes import ConversationMode, PhilosophicalLens
from denkraum.insights.memory_recall import MemoryRecallService, WeeklyInsightService
from denkraum.llm.mock_adapter import MockAdapter
from denkraum.memory.models import JournalEntry
from denkraum.memory.sqlite_store import SQLiteMemoryStore


def _store_entry(
    store: SQLiteMemoryStore,
    *,
    user_id: int,
    created_at: datetime,
    summary: str,
    hidden_thesis: str,
    insight_text: str,
    themes: list[str] | None = None,
    mode: ConversationMode = ConversationMode.DEEP,
    lens: PhilosophicalLens = PhilosophicalLens.SKEPTICAL,
) -> JournalEntry:
    session = ConversationSession(
        user_id=user_id,
        mode=mode,
        lens=lens,
        state=SessionState.COMPLETED,
        started_at=created_at,
        updated_at=created_at,
        completed_at=created_at,
        has_saveable_reflection_draft=True,
    )
    session.raw_user_messages.append(RawUserMessage(text=summary, created_at=created_at))
    session.last_user_message_at = created_at
    session.reflection_draft = ReflectionDraft(
        summary=summary,
        hidden_thesis=hidden_thesis,
        insight_text=insight_text,
        extracted_themes=themes or [],
        created_at=created_at,
        updated_at=created_at,
    )
    return store.finalize_session(session)


@pytest.fixture
def recall_store(tmp_path: Path) -> SQLiteMemoryStore:
    store = SQLiteMemoryStore(tmp_path / "denkraum.db")
    store.initialize()
    base = datetime(2026, 3, 10, 8, 0, tzinfo=UTC)
    _store_entry(
        store,
        user_id=12,
        created_at=base,
        summary="I kept calling delay prudence.",
        hidden_thesis="Delay was mostly fear dressed as caution.",
        insight_text="I was postponing a conversation to avoid the reaction.",
        themes=["delay", "fear", "conversation"],
    )
    _store_entry(
        store,
        user_id=12,
        created_at=base + timedelta(days=1),
        summary="A work note about scattered focus.",
        hidden_thesis="Fatigue was real but not central.",
        insight_text="The day felt noisy but structurally unimportant.",
        themes=["work", "fatigue"],
        mode=ConversationMode.QUICK,
        lens=PhilosophicalLens.NEUTRAL,
    )
    _store_entry(
        store,
        user_id=12,
        created_at=base + timedelta(days=2),
        summary="I still wanted honesty without the social cost.",
        hidden_thesis="Approval was shaping the delay.",
        insight_text="I wanted the truth without disappointing anyone.",
        themes=["approval", "honesty", "delay"],
    )
    return store


def _weekly_session() -> ConversationSession:
    now = datetime(2026, 3, 17, 9, 0, tzinfo=UTC)
    session = ConversationSession(
        user_id=12,
        mode=ConversationMode.WEEKLY,
        lens=PhilosophicalLens.SKEPTICAL,
        state=SessionState.REFLECTING,
        started_at=now,
        updated_at=now,
        has_saveable_reflection_draft=True,
    )
    session.raw_user_messages.extend(
        [
            RawUserMessage(text="This week I kept delaying one honest conversation.", created_at=now),
            RawUserMessage(text="The same pressure returned whenever I tried to postpone it.", created_at=now + timedelta(minutes=5)),
        ]
    )
    session.last_user_message_at = session.raw_user_messages[-1].created_at
    return session


def test_memory_recall_ranks_by_overlap_and_context(recall_store: SQLiteMemoryStore):
    service = MemoryRecallService(repository=recall_store)

    result = service.recall_for_theme(
        user_id=12,
        query_text="I am delaying honesty because I do not want the reaction.",
        mode="deep",
        lens="skeptical",
        limit=2,
    )

    assert result.top_candidate is not None
    assert "honesty" in result.top_candidate.short_note().lower() or "delay" in result.top_candidate.short_note().lower()
    assert len(result.candidates) == 2


def test_memory_recall_handles_empty_history(tmp_path: Path):
    store = SQLiteMemoryStore(tmp_path / "denkraum.db")
    store.initialize()
    service = MemoryRecallService(repository=store)

    result = service.recall_for_theme(user_id=99, query_text="delay and pressure", limit=1)

    assert result.top_candidate is None
    assert "No clearly relevant earlier note" in result.render_top_card()


@pytest.mark.asyncio
async def test_weekly_insight_service_generates_report_and_persists_metadata(recall_store: SQLiteMemoryStore):
    recall_service = MemoryRecallService(repository=recall_store)
    weekly_service = WeeklyInsightService(
        adapter=MockAdapter(
            model="mock-v1",
            canned_text=(
                "{"
                '"recurring_tensions":"You keep wanting honesty without the immediate social cost.",'
                '"unfinished_questions":"What consequence still feels too expensive to absorb?",'
                '"repeated_emotional_signatures":"Delay, pressure, reluctant clarity.",'
                '"unwritten_sentence":"You keep asking time to solve what only a cleaner decision will solve.",'
                '"weekly_meta_insight":"The week did not lack insight; it lacked a tolerated consequence.",'
                '"relevant_memory_note":"Earlier in the week you already named delay as fear.",'
                '"saveable_entry":"The week circled one known truth: delay was not creating clarity, only postponing its price."'
                "}"
            ),
        ),
        repository=recall_store,
        recall_service=recall_service,
    )
    session = _weekly_session()

    result = await weekly_service.generate_for_session(session)

    assert "Wochenblick" in result.text
    assert "Ein Satz, den du selbst so wohl nicht geschrieben hattest" in result.text
    assert session.reflection_draft is not None
    assert session.reflection_draft.summary == "The week did not lack insight; it lacked a tolerated consequence."
    assert "weekly_report" in session.reflection_draft.score_metadata
    assert "memory_recall" in session.reflection_draft.score_metadata


@pytest.mark.asyncio
async def test_weekly_insight_service_recovers_on_sparse_or_malformed_output(recall_store: SQLiteMemoryStore):
    recall_service = MemoryRecallService(repository=recall_store)
    weekly_service = WeeklyInsightService(
        adapter=MockAdapter(model="mock-v1"),
        repository=recall_store,
        recall_service=recall_service,
    )
    session = _weekly_session()

    result = await weekly_service.generate_for_session(session)

    assert result.text
    assert "Wochenblick" in result.text
    assert result.insight.weekly_meta_insight is not None
