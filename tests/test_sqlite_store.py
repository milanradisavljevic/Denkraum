from __future__ import annotations

from datetime import UTC, datetime, timedelta
import sqlite3
from pathlib import Path

from denkraum.conversation.models import ConversationSession, RawUserMessage, ReflectionDraft, SessionState
from denkraum.conversation.modes import ConversationMode, PhilosophicalLens
from denkraum.conversation.session_manager import SessionManager
from denkraum.memory.sqlite_store import SCHEMA_VERSION, SQLiteMemoryStore


def test_database_initialization_creates_expected_tables(tmp_path: Path):
    database_path = tmp_path / "denkraum.db"
    store = SQLiteMemoryStore(database_path)

    store.initialize()

    assert database_path.exists()
    with sqlite3.connect(database_path) as connection:
        tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type IN ('table', 'view')"
            ).fetchall()
        }
        version = connection.execute("PRAGMA user_version").fetchone()[0]

    assert {"sessions", "session_messages", "journal_entries"} <= tables
    assert version == SCHEMA_VERSION


def test_create_read_and_search_entry_flows(tmp_path: Path):
    store = SQLiteMemoryStore(tmp_path / "denkraum.db")
    store.initialize()

    started_at = datetime(2026, 3, 1, 8, 0, tzinfo=UTC)
    session = ConversationSession(
        user_id=5,
        mode=ConversationMode.DEEP,
        lens=PhilosophicalLens.SKEPTICAL,
        state=SessionState.CAPTURING,
        started_at=started_at,
        updated_at=started_at,
    )
    created = store.create_session(session)
    session.persistent_session_id = created.session_id

    message = RawUserMessage(text="I keep rehearsing the same argument with my brother.", created_at=started_at)
    session.raw_user_messages.append(message)
    session.last_user_message_at = message.created_at
    store.append_message_to_session(session.persistent_session_id, message)

    session.state = SessionState.COMPLETED
    session.has_saveable_reflection_draft = True
    session.completed_at = started_at + timedelta(hours=1)
    session.updated_at = session.completed_at
    session.reflection_draft = ReflectionDraft(
        summary="A skeptical reflection on repeated family conflict.",
        hidden_thesis="I may be protecting a self-image more than the relationship.",
        insight_text="The same conflict keeps returning because the underlying assumption is untouched.",
        extracted_themes=["family", "recurrence"],
        mentioned_entities=["brother"],
        loop_tags=["rehearsal"],
        confidence_score=0.72,
        score_metadata={"source": "test"},
        created_at=session.completed_at,
        updated_at=session.completed_at,
    )

    entry = store.finalize_session(session)
    recent = store.fetch_recent_entries(user_id=5)
    fetched = store.fetch_entry_by_id(entry.entry_id)
    searched = store.search_entries("brother", user_id=5)
    by_range = store.fetch_entries_by_date_range(
        user_id=5,
        start=started_at - timedelta(days=1),
        end=started_at + timedelta(days=1),
    )
    by_mode = store.fetch_entries_by_mode(user_id=5, mode=ConversationMode.DEEP)
    relevant = store.fetch_recent_entries_relevant_to_topic(user_id=5, topic="family conflict")

    assert entry.entry_id is not None
    assert recent[0].entry_id == entry.entry_id
    assert fetched is not None
    assert fetched.summary == "A skeptical reflection on repeated family conflict."
    assert fetched.hidden_thesis is not None
    assert fetched.extracted_themes == ["family", "recurrence"]
    assert searched and searched[0].entry_id == entry.entry_id
    assert by_range and by_range[0].entry_id == entry.entry_id
    assert by_mode and by_mode[0].entry_id == entry.entry_id
    assert relevant and relevant[0].entry_id == entry.entry_id

    store._supports_fts = False
    fallback_results = store.search_entries("untouched", user_id=5)
    assert fallback_results and fallback_results[0].entry_id == entry.entry_id


def test_session_manager_finalizes_session_into_entry(tmp_path: Path):
    store = SQLiteMemoryStore(tmp_path / "denkraum.db")
    store.initialize()
    manager = SessionManager(default_mode=ConversationMode.DEEP, repository=store)

    manager.handle_user_message(user_id=11, text="I keep avoiding one obvious conversation.")
    manager.handle_user_message(user_id=11, text="The fear is mostly about disappointing someone.")
    manager.handle_user_message(user_id=11, text="Avoidance now costs more than honesty would.")
    saved = manager.save_session(user_id=11)

    session = manager.get(user_id=11)
    entries = store.fetch_recent_entries(user_id=11)

    assert saved.state is SessionState.COMPLETED
    assert session is not None
    assert session.persistent_session_id is not None
    assert session.finalized_entry_id is not None
    assert entries and entries[0].entry_id == session.finalized_entry_id

    with sqlite3.connect(tmp_path / "denkraum.db") as connection:
        message_count = connection.execute(
            "SELECT COUNT(*) FROM session_messages WHERE session_id = ?",
            (session.persistent_session_id,),
        ).fetchone()[0]

    assert message_count == 3
