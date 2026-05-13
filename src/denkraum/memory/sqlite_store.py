"""SQLite-backed persistence layer for Denkraum sessions and entries."""

from __future__ import annotations

from datetime import UTC, datetime
import json
from pathlib import Path
import sqlite3
from typing import Any

from denkraum.conversation.models import ConversationSession, RawUserMessage
from denkraum.memory.models import JournalEntry, SessionMessageRecord, SessionRecord

SCHEMA_PATH = Path(__file__).with_name("schema.sql")
SCHEMA_VERSION = 3

ENTRY_SELECT_COLUMNS = """
    id, session_id, user_id, mode, lens, preferred_language, thinker, body, summary, hidden_thesis,
    insight_text, clarifying_question_1, clarifying_question_2,
    mirror_control, mirror_distortion, mirror_avoidance, mirror_future_self,
    relevant_memory_note, compressed_truth, saveable_entry, mirror_text,
    mirror_generated_at, extracted_themes, mentioned_entities, loop_tags,
    confidence_score, score_metadata, created_at, updated_at
"""

SESSION_MIGRATION_COLUMNS: dict[str, str] = {
    "preferred_language": "TEXT NOT NULL DEFAULT 'de'",
    "thinker": "TEXT",
    "generated_clarifying_question_1": "TEXT",
    "generated_clarifying_question_2": "TEXT",
    "mirror_control": "TEXT",
    "mirror_distortion": "TEXT",
    "mirror_avoidance": "TEXT",
    "mirror_future_self": "TEXT",
    "relevant_memory_note": "TEXT",
    "compressed_truth": "TEXT",
    "saveable_entry": "TEXT",
    "mirror_text": "TEXT",
    "mirror_generated_at": "TEXT",
}

ENTRY_MIGRATION_COLUMNS: dict[str, str] = {
    "preferred_language": "TEXT NOT NULL DEFAULT 'de'",
    "thinker": "TEXT",
    "clarifying_question_1": "TEXT",
    "clarifying_question_2": "TEXT",
    "mirror_control": "TEXT",
    "mirror_distortion": "TEXT",
    "mirror_avoidance": "TEXT",
    "mirror_future_self": "TEXT",
    "relevant_memory_note": "TEXT",
    "compressed_truth": "TEXT",
    "saveable_entry": "TEXT",
    "mirror_text": "TEXT",
    "mirror_generated_at": "TEXT",
}


def _to_storage_timestamp(value: datetime | None) -> str | None:
    if value is None:
        return None
    return value.astimezone(UTC).isoformat()


def _from_storage_timestamp(value: str | None) -> datetime | None:
    if value is None:
        return None
    return datetime.fromisoformat(value)


def _json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=True, sort_keys=True)


def _json_loads_list(value: str | None) -> list[str]:
    if not value:
        return []
    loaded = json.loads(value)
    return list(loaded) if isinstance(loaded, list) else []


def _json_loads_dict(value: str | None) -> dict[str, Any]:
    if not value:
        return {}
    loaded = json.loads(value)
    return dict(loaded) if isinstance(loaded, dict) else {}


def _mirror_text_from_values(
    control: str | None,
    distortion: str | None,
    avoidance: str | None,
    future_self: str | None,
    compressed_truth: str | None,
) -> str | None:
    parts: list[str] = []
    if control:
        parts.append(f"Control\n{control}")
    if distortion:
        parts.append(f"Distortion\n{distortion}")
    if avoidance:
        parts.append(f"Avoidance\n{avoidance}")
    if future_self:
        parts.append(f"72-hour self\n{future_self}")
    if compressed_truth:
        parts.append(f"Compressed truth\n{compressed_truth}")
    return "\n\n".join(parts) if parts else None


class SQLiteMemoryStore:
    """Explicit SQLite repository for sessions, messages, and journal entries."""

    def __init__(self, database_path: Path) -> None:
        self.database_path = database_path
        self._supports_fts = False

    @property
    def supports_fts(self) -> bool:
        """Return whether the current SQLite build supports FTS5."""

        return self._supports_fts

    def initialize(self) -> None:
        """Create the SQLite database, bootstrap schema, and enable optional FTS."""

        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            schema = SCHEMA_PATH.read_text(encoding="utf-8")
            connection.executescript(schema)
            self._run_migrations(connection)
            self._supports_fts = self._detect_fts5_support(connection)
            if self._supports_fts:
                self._ensure_fts_schema(connection)
            connection.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
            connection.commit()

    def create_session(self, session: ConversationSession) -> SessionRecord:
        """Persist a newly started session and return its stored record."""

        with self._connect() as connection:
            cursor = connection.execute(
                """
                INSERT INTO sessions (
                    user_id, mode, lens, preferred_language, thinker, state, clarification_started,
                    has_saveable_reflection_draft, generated_summary,
                    generated_hidden_thesis, generated_insight_text,
                    generated_clarifying_question_1, generated_clarifying_question_2,
                    mirror_control, mirror_distortion, mirror_avoidance,
                    mirror_future_self, relevant_memory_note, compressed_truth,
                    saveable_entry, mirror_text, mirror_generated_at,
                    extracted_themes, mentioned_entities, loop_tags,
                    confidence_score, score_metadata, started_at, updated_at,
                    last_user_message_at, completed_at, cancelled_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                self._session_values(session),
            )
            session_id = int(cursor.lastrowid)
            connection.commit()
        return SessionRecord(
            **self._session_record_kwargs(session=session, session_id=session_id)
        )

    def update_session(self, session: ConversationSession) -> SessionRecord:
        """Persist the latest mutable state for an existing session."""

        if session.persistent_session_id is None:
            stored = self.create_session(session)
            session.persistent_session_id = stored.session_id
            return stored

        with self._connect() as connection:
            connection.execute(
                """
                UPDATE sessions
                SET mode = ?, lens = ?, preferred_language = ?, thinker = ?, state = ?, clarification_started = ?,
                    has_saveable_reflection_draft = ?, generated_summary = ?,
                    generated_hidden_thesis = ?, generated_insight_text = ?,
                    generated_clarifying_question_1 = ?, generated_clarifying_question_2 = ?,
                    mirror_control = ?, mirror_distortion = ?, mirror_avoidance = ?,
                    mirror_future_self = ?, relevant_memory_note = ?, compressed_truth = ?,
                    saveable_entry = ?, mirror_text = ?, mirror_generated_at = ?,
                    extracted_themes = ?, mentioned_entities = ?, loop_tags = ?,
                    confidence_score = ?, score_metadata = ?, started_at = ?,
                    updated_at = ?, last_user_message_at = ?, completed_at = ?, cancelled_at = ?
                WHERE id = ?
                """,
                (
                    session.mode.value,
                    session.lens.value,
                    session.preferred_language.value,
                    session.thinker,
                    session.state.value,
                    int(session.clarification_started),
                    int(session.has_saveable_reflection_draft),
                    session.reflection_draft.summary if session.reflection_draft else None,
                    session.reflection_draft.hidden_thesis if session.reflection_draft else None,
                    session.reflection_draft.insight_text if session.reflection_draft else None,
                    session.reflection_draft.clarifying_question_1 if session.reflection_draft else None,
                    session.reflection_draft.clarifying_question_2 if session.reflection_draft else None,
                    session.reflection_draft.mirror_control if session.reflection_draft else None,
                    session.reflection_draft.mirror_distortion if session.reflection_draft else None,
                    session.reflection_draft.mirror_avoidance if session.reflection_draft else None,
                    session.reflection_draft.mirror_future_self if session.reflection_draft else None,
                    session.reflection_draft.relevant_memory_note if session.reflection_draft else None,
                    session.reflection_draft.compressed_truth if session.reflection_draft else None,
                    session.reflection_draft.saveable_entry if session.reflection_draft else None,
                    _mirror_text_from_values(
                        session.reflection_draft.mirror_control if session.reflection_draft else None,
                        session.reflection_draft.mirror_distortion if session.reflection_draft else None,
                        session.reflection_draft.mirror_avoidance if session.reflection_draft else None,
                        session.reflection_draft.mirror_future_self if session.reflection_draft else None,
                        session.reflection_draft.compressed_truth if session.reflection_draft else None,
                    ),
                    _to_storage_timestamp(
                        session.reflection_draft.mirror_generated_at if session.reflection_draft else None
                    ),
                    _json_dumps(
                        session.reflection_draft.extracted_themes if session.reflection_draft else []
                    ),
                    _json_dumps(
                        session.reflection_draft.mentioned_entities if session.reflection_draft else []
                    ),
                    _json_dumps(session.reflection_draft.loop_tags if session.reflection_draft else []),
                    session.reflection_draft.confidence_score if session.reflection_draft else None,
                    _json_dumps(
                        session.reflection_draft.score_metadata if session.reflection_draft else {}
                    ),
                    _to_storage_timestamp(session.started_at),
                    _to_storage_timestamp(session.updated_at),
                    _to_storage_timestamp(session.last_user_message_at),
                    _to_storage_timestamp(session.completed_at),
                    _to_storage_timestamp(session.cancelled_at),
                    session.persistent_session_id,
                ),
            )
            connection.commit()

        return SessionRecord(
            **self._session_record_kwargs(
                session=session,
                session_id=session.persistent_session_id,
            )
        )

    def append_message_to_session(
        self,
        session_id: int,
        message: RawUserMessage,
        role: str = "user",
    ) -> SessionMessageRecord:
        """Persist a new message within a session."""

        with self._connect() as connection:
            cursor = connection.execute(
                """
                INSERT INTO session_messages (session_id, role, body, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (
                    session_id,
                    role,
                    message.text,
                    _to_storage_timestamp(message.created_at),
                ),
            )
            connection.commit()
            message_id = int(cursor.lastrowid)
        return SessionMessageRecord(
            message_id=message_id,
            session_id=session_id,
            role=role,
            body=message.text,
            created_at=message.created_at,
        )

    def finalize_session(self, session: ConversationSession) -> JournalEntry:
        """Persist a completed session as a journal entry."""

        if session.persistent_session_id is None:
            stored = self.create_session(session)
            session.persistent_session_id = stored.session_id
        else:
            self.update_session(session)

        body = self._build_entry_body(session)
        summary = session.reflection_draft.summary if session.reflection_draft else None
        hidden_thesis = session.reflection_draft.hidden_thesis if session.reflection_draft else None
        insight_text = session.reflection_draft.insight_text if session.reflection_draft else None
        clarifying_question_1 = (
            session.reflection_draft.clarifying_question_1 if session.reflection_draft else None
        )
        clarifying_question_2 = (
            session.reflection_draft.clarifying_question_2 if session.reflection_draft else None
        )
        mirror_control = session.reflection_draft.mirror_control if session.reflection_draft else None
        mirror_distortion = (
            session.reflection_draft.mirror_distortion if session.reflection_draft else None
        )
        mirror_avoidance = session.reflection_draft.mirror_avoidance if session.reflection_draft else None
        mirror_future_self = (
            session.reflection_draft.mirror_future_self if session.reflection_draft else None
        )
        relevant_memory_note = (
            session.reflection_draft.relevant_memory_note if session.reflection_draft else None
        )
        compressed_truth = session.reflection_draft.compressed_truth if session.reflection_draft else None
        saveable_entry = session.reflection_draft.saveable_entry if session.reflection_draft else None
        mirror_generated_at = (
            session.reflection_draft.mirror_generated_at if session.reflection_draft else None
        )
        mirror_text = _mirror_text_from_values(
            mirror_control,
            mirror_distortion,
            mirror_avoidance,
            mirror_future_self,
            compressed_truth,
        )
        extracted_themes = session.reflection_draft.extracted_themes if session.reflection_draft else []
        mentioned_entities = (
            session.reflection_draft.mentioned_entities if session.reflection_draft else []
        )
        loop_tags = session.reflection_draft.loop_tags if session.reflection_draft else []
        confidence_score = session.reflection_draft.confidence_score if session.reflection_draft else None
        score_metadata = session.reflection_draft.score_metadata if session.reflection_draft else {}

        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO journal_entries (
                    session_id, user_id, mode, lens, preferred_language, thinker, body, summary,
                    hidden_thesis, insight_text, clarifying_question_1, clarifying_question_2,
                    mirror_control, mirror_distortion, mirror_avoidance, mirror_future_self,
                    relevant_memory_note, compressed_truth, saveable_entry, mirror_text,
                    mirror_generated_at, extracted_themes,
                    mentioned_entities, loop_tags, confidence_score,
                    score_metadata, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    user_id = excluded.user_id,
                    mode = excluded.mode,
                    lens = excluded.lens,
                    preferred_language = excluded.preferred_language,
                    thinker = excluded.thinker,
                    body = excluded.body,
                    summary = excluded.summary,
                    hidden_thesis = excluded.hidden_thesis,
                    insight_text = excluded.insight_text,
                    clarifying_question_1 = excluded.clarifying_question_1,
                    clarifying_question_2 = excluded.clarifying_question_2,
                    mirror_control = excluded.mirror_control,
                    mirror_distortion = excluded.mirror_distortion,
                    mirror_avoidance = excluded.mirror_avoidance,
                    mirror_future_self = excluded.mirror_future_self,
                    relevant_memory_note = excluded.relevant_memory_note,
                    compressed_truth = excluded.compressed_truth,
                    saveable_entry = excluded.saveable_entry,
                    mirror_text = excluded.mirror_text,
                    mirror_generated_at = excluded.mirror_generated_at,
                    extracted_themes = excluded.extracted_themes,
                    mentioned_entities = excluded.mentioned_entities,
                    loop_tags = excluded.loop_tags,
                    confidence_score = excluded.confidence_score,
                    score_metadata = excluded.score_metadata,
                    updated_at = excluded.updated_at
                """,
                (
                    session.persistent_session_id,
                    session.user_id,
                    session.mode.value,
                    session.lens.value,
                    session.preferred_language.value,
                    session.thinker,
                    body,
                    summary,
                    hidden_thesis,
                    insight_text,
                    clarifying_question_1,
                    clarifying_question_2,
                    mirror_control,
                    mirror_distortion,
                    mirror_avoidance,
                    mirror_future_self,
                    relevant_memory_note,
                    compressed_truth,
                    saveable_entry,
                    mirror_text,
                    _to_storage_timestamp(mirror_generated_at),
                    _json_dumps(extracted_themes),
                    _json_dumps(mentioned_entities),
                    _json_dumps(loop_tags),
                    confidence_score,
                    _json_dumps(score_metadata),
                    _to_storage_timestamp(session.completed_at or session.updated_at),
                    _to_storage_timestamp(session.updated_at),
                ),
            )
            row = connection.execute(
                "SELECT id FROM journal_entries WHERE session_id = ?",
                (session.persistent_session_id,),
            ).fetchone()
            entry_id = int(row[0])
            if self._supports_fts:
                self._upsert_fts_entry(
                    connection=connection,
                    entry_id=entry_id,
                    body=body,
                    summary=summary,
                    hidden_thesis=hidden_thesis,
                    insight_text=insight_text,
                    mirror_text=mirror_text,
                )
            connection.commit()

        return JournalEntry(
            entry_id=entry_id,
            session_id=session.persistent_session_id,
            user_id=session.user_id,
            mode=session.mode.value,
            lens=session.lens.value,
            preferred_language=session.preferred_language.value,
            thinker=session.thinker,
            body=body,
            summary=summary,
            hidden_thesis=hidden_thesis,
            insight_text=insight_text,
            clarifying_question_1=clarifying_question_1,
            clarifying_question_2=clarifying_question_2,
            mirror_control=mirror_control,
            mirror_distortion=mirror_distortion,
            mirror_avoidance=mirror_avoidance,
            mirror_future_self=mirror_future_self,
            relevant_memory_note=relevant_memory_note,
            compressed_truth=compressed_truth,
            saveable_entry=saveable_entry,
            mirror_text=mirror_text,
            mirror_generated_at=mirror_generated_at,
            extracted_themes=extracted_themes,
            mentioned_entities=mentioned_entities,
            loop_tags=loop_tags,
            confidence_score=confidence_score,
            score_metadata=score_metadata,
            created_at=session.completed_at or session.updated_at,
            updated_at=session.updated_at,
        )

    def store_mirror_for_entry(self, entry: JournalEntry) -> JournalEntry:
        """Persist mirror content for an existing journal entry."""

        if entry.entry_id is None:
            raise ValueError("entry_id is required to store mirror content")

        with self._connect() as connection:
            connection.execute(
                """
                UPDATE journal_entries
                SET mirror_control = ?, mirror_distortion = ?, mirror_avoidance = ?,
                    mirror_future_self = ?, relevant_memory_note = ?, compressed_truth = ?,
                    mirror_text = ?, mirror_generated_at = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    entry.mirror_control,
                    entry.mirror_distortion,
                    entry.mirror_avoidance,
                    entry.mirror_future_self,
                    entry.relevant_memory_note,
                    entry.compressed_truth,
                    entry.mirror_text,
                    _to_storage_timestamp(entry.mirror_generated_at),
                    _to_storage_timestamp(entry.updated_at),
                    entry.entry_id,
                ),
            )
            connection.commit()
        return entry

    def store_loop_annotations(self, entry: JournalEntry) -> JournalEntry:
        """Persist loop tags and score metadata for an existing journal entry."""

        if entry.entry_id is None:
            raise ValueError("entry_id is required to store loop annotations")

        with self._connect() as connection:
            connection.execute(
                """
                UPDATE journal_entries
                SET loop_tags = ?, confidence_score = ?, score_metadata = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    _json_dumps(entry.loop_tags),
                    entry.confidence_score,
                    _json_dumps(entry.score_metadata),
                    _to_storage_timestamp(entry.updated_at),
                    entry.entry_id,
                ),
            )
            if self._supports_fts:
                self._upsert_fts_entry(
                    connection=connection,
                    entry_id=entry.entry_id,
                    body=entry.body,
                    summary=entry.summary,
                    hidden_thesis=entry.hidden_thesis,
                    insight_text=entry.insight_text,
                    mirror_text=entry.mirror_text,
                )
            connection.commit()
        return entry

    def fetch_recent_entries(self, user_id: int, limit: int = 10) -> list[JournalEntry]:
        """Return recent journal entries for a user."""

        with self._connect() as connection:
            rows = connection.execute(
                f"""
                SELECT {ENTRY_SELECT_COLUMNS}
                FROM journal_entries
                WHERE user_id = ?
                ORDER BY datetime(created_at) DESC
                LIMIT ?
                """,
                (user_id, limit),
            ).fetchall()
        return [self._row_to_entry(row) for row in rows]

    def fetch_entry_by_id(self, entry_id: int) -> JournalEntry | None:
        """Return a single journal entry by id."""

        with self._connect() as connection:
            row = connection.execute(
                f"""
                SELECT {ENTRY_SELECT_COLUMNS}
                FROM journal_entries
                WHERE id = ?
                """,
                (entry_id,),
            ).fetchone()
        return self._row_to_entry(row) if row is not None else None

    def search_entries(
        self,
        keyword: str,
        *,
        user_id: int | None = None,
        limit: int = 10,
    ) -> list[JournalEntry]:
        """Search entries by keyword using FTS5 when available."""

        if self._supports_fts:
            try:
                return self._search_entries_fts(keyword=keyword, user_id=user_id, limit=limit)
            except sqlite3.OperationalError:
                return self._search_entries_like(keyword=keyword, user_id=user_id, limit=limit)
        return self._search_entries_like(keyword=keyword, user_id=user_id, limit=limit)

    def fetch_entries_by_date_range(
        self,
        user_id: int,
        start: datetime,
        end: datetime,
    ) -> list[JournalEntry]:
        """Return entries created inside a date range."""

        with self._connect() as connection:
            rows = connection.execute(
                f"""
                SELECT {ENTRY_SELECT_COLUMNS}
                FROM journal_entries
                WHERE user_id = ?
                  AND datetime(created_at) BETWEEN datetime(?) AND datetime(?)
                ORDER BY datetime(created_at) DESC
                """,
                (user_id, _to_storage_timestamp(start), _to_storage_timestamp(end)),
            ).fetchall()
        return [self._row_to_entry(row) for row in rows]

    def fetch_entries_by_mode(
        self,
        user_id: int,
        mode: str,
        *,
        limit: int = 10,
    ) -> list[JournalEntry]:
        """Return recent entries for a given reflection mode."""

        resolved_mode = mode.value if hasattr(mode, "value") else str(mode)
        with self._connect() as connection:
            rows = connection.execute(
                f"""
                SELECT {ENTRY_SELECT_COLUMNS}
                FROM journal_entries
                WHERE user_id = ? AND mode = ?
                ORDER BY datetime(created_at) DESC
                LIMIT ?
                """,
                (user_id, resolved_mode, limit),
            ).fetchall()
        return [self._row_to_entry(row) for row in rows]

    def fetch_recent_entries_relevant_to_topic(
        self,
        user_id: int,
        topic: str,
        *,
        limit: int = 5,
    ) -> list[JournalEntry]:
        """Return recent entries relevant to a topic or phrase."""

        matches = self.search_entries(topic, user_id=user_id, limit=max(limit * 3, limit))
        return matches[:limit]

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def _session_values(self, session: ConversationSession) -> tuple[Any, ...]:
        draft = session.reflection_draft
        return (
            session.user_id,
            session.mode.value,
            session.lens.value,
            session.preferred_language.value,
            session.thinker,
            session.state.value,
            int(session.clarification_started),
            int(session.has_saveable_reflection_draft),
            draft.summary if draft else None,
            draft.hidden_thesis if draft else None,
            draft.insight_text if draft else None,
            draft.clarifying_question_1 if draft else None,
            draft.clarifying_question_2 if draft else None,
            draft.mirror_control if draft else None,
            draft.mirror_distortion if draft else None,
            draft.mirror_avoidance if draft else None,
            draft.mirror_future_self if draft else None,
            draft.relevant_memory_note if draft else None,
            draft.compressed_truth if draft else None,
            draft.saveable_entry if draft else None,
            _mirror_text_from_values(
                draft.mirror_control if draft else None,
                draft.mirror_distortion if draft else None,
                draft.mirror_avoidance if draft else None,
                draft.mirror_future_self if draft else None,
                draft.compressed_truth if draft else None,
            ),
            _to_storage_timestamp(draft.mirror_generated_at if draft else None),
            _json_dumps(draft.extracted_themes if draft else []),
            _json_dumps(draft.mentioned_entities if draft else []),
            _json_dumps(draft.loop_tags if draft else []),
            draft.confidence_score if draft else None,
            _json_dumps(draft.score_metadata if draft else {}),
            _to_storage_timestamp(session.started_at),
            _to_storage_timestamp(session.updated_at),
            _to_storage_timestamp(session.last_user_message_at),
            _to_storage_timestamp(session.completed_at),
            _to_storage_timestamp(session.cancelled_at),
        )

    def _detect_fts5_support(self, connection: sqlite3.Connection) -> bool:
        try:
            connection.execute(
                "CREATE VIRTUAL TABLE IF NOT EXISTS temp.fts5_probe USING fts5(content)"
            )
            connection.execute("DROP TABLE IF EXISTS temp.fts5_probe")
            return True
        except sqlite3.OperationalError:
            return False

    def _ensure_fts_schema(self, connection: sqlite3.Connection) -> None:
        connection.execute(
            """
            CREATE VIRTUAL TABLE IF NOT EXISTS journal_entry_fts
            USING fts5(
                entry_id UNINDEXED,
                body,
                summary,
                hidden_thesis,
                insight_text,
                mirror_text
            )
            """
        )

    def _upsert_fts_entry(
        self,
        *,
        connection: sqlite3.Connection,
        entry_id: int,
        body: str,
        summary: str | None,
        hidden_thesis: str | None,
        insight_text: str | None,
        mirror_text: str | None = None,
    ) -> None:
        connection.execute("DELETE FROM journal_entry_fts WHERE entry_id = ?", (entry_id,))
        connection.execute(
            """
            INSERT INTO journal_entry_fts (entry_id, body, summary, hidden_thesis, insight_text, mirror_text)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (entry_id, body, summary, hidden_thesis, insight_text, mirror_text),
        )

    def _search_entries_fts(
        self,
        *,
        keyword: str,
        user_id: int | None,
        limit: int,
    ) -> list[JournalEntry]:
        params: list[Any] = [keyword]
        where_clause = ""
        if user_id is not None:
            where_clause = "AND e.user_id = ?"
            params.append(user_id)
        params.append(limit)
        with self._connect() as connection:
            rows = connection.execute(
                f"""
                SELECT {", ".join(f"e.{column.strip()}" for column in ENTRY_SELECT_COLUMNS.split(","))}
                FROM journal_entry_fts f
                JOIN journal_entries e ON e.id = CAST(f.entry_id AS INTEGER)
                WHERE journal_entry_fts MATCH ?
                {where_clause}
                ORDER BY bm25(journal_entry_fts), datetime(e.created_at) DESC
                LIMIT ?
                """,
                params,
            ).fetchall()
        return [self._row_to_entry(row) for row in rows]

    def _search_entries_like(
        self,
        *,
        keyword: str,
        user_id: int | None,
        limit: int,
    ) -> list[JournalEntry]:
        pattern = f"%{keyword.lower()}%"
        params: list[Any] = [pattern, pattern, pattern, pattern, pattern]
        where_clause = """
            WHERE (
                lower(body) LIKE ?
                OR lower(COALESCE(summary, '')) LIKE ?
                OR lower(COALESCE(hidden_thesis, '')) LIKE ?
                OR lower(COALESCE(insight_text, '')) LIKE ?
                OR lower(COALESCE(mirror_text, '')) LIKE ?
            )
        """
        if user_id is not None:
            where_clause += " AND user_id = ?"
            params.append(user_id)
        params.append(limit)
        with self._connect() as connection:
            rows = connection.execute(
                f"""
                SELECT {ENTRY_SELECT_COLUMNS}
                FROM journal_entries
                {where_clause}
                ORDER BY datetime(created_at) DESC
                LIMIT ?
                """,
                params,
            ).fetchall()
        return [self._row_to_entry(row) for row in rows]

    def _row_to_entry(self, row: sqlite3.Row) -> JournalEntry:
        return JournalEntry(
            entry_id=int(row["id"]),
            session_id=row["session_id"],
            user_id=int(row["user_id"]),
            mode=row["mode"],
            lens=row["lens"],
            preferred_language=row["preferred_language"] or "de",
            thinker=row["thinker"],
            body=row["body"],
            summary=row["summary"],
            hidden_thesis=row["hidden_thesis"],
            insight_text=row["insight_text"],
            clarifying_question_1=row["clarifying_question_1"],
            clarifying_question_2=row["clarifying_question_2"],
            mirror_control=row["mirror_control"],
            mirror_distortion=row["mirror_distortion"],
            mirror_avoidance=row["mirror_avoidance"],
            mirror_future_self=row["mirror_future_self"],
            relevant_memory_note=row["relevant_memory_note"],
            compressed_truth=row["compressed_truth"],
            saveable_entry=row["saveable_entry"],
            mirror_text=row["mirror_text"],
            mirror_generated_at=_from_storage_timestamp(row["mirror_generated_at"]),
            extracted_themes=_json_loads_list(row["extracted_themes"]),
            mentioned_entities=_json_loads_list(row["mentioned_entities"]),
            loop_tags=_json_loads_list(row["loop_tags"]),
            confidence_score=row["confidence_score"],
            score_metadata=_json_loads_dict(row["score_metadata"]),
            created_at=_from_storage_timestamp(row["created_at"]) or datetime.now(UTC),
            updated_at=_from_storage_timestamp(row["updated_at"]) or datetime.now(UTC),
        )

    def _session_record_kwargs(
        self,
        *,
        session: ConversationSession,
        session_id: int | None,
    ) -> dict[str, Any]:
        draft = session.reflection_draft
        return {
            "session_id": session_id,
            "user_id": session.user_id,
            "mode": session.mode.value,
            "lens": session.lens.value,
            "preferred_language": session.preferred_language.value,
            "thinker": session.thinker,
            "state": session.state.value,
            "started_at": session.started_at,
            "updated_at": session.updated_at,
            "clarification_started": session.clarification_started,
            "has_saveable_reflection_draft": session.has_saveable_reflection_draft,
            "last_user_message_at": session.last_user_message_at,
            "completed_at": session.completed_at,
            "cancelled_at": session.cancelled_at,
            "generated_summary": draft.summary if draft else None,
            "generated_hidden_thesis": draft.hidden_thesis if draft else None,
            "generated_insight_text": draft.insight_text if draft else None,
            "generated_clarifying_question_1": draft.clarifying_question_1 if draft else None,
            "generated_clarifying_question_2": draft.clarifying_question_2 if draft else None,
            "mirror_control": draft.mirror_control if draft else None,
            "mirror_distortion": draft.mirror_distortion if draft else None,
            "mirror_avoidance": draft.mirror_avoidance if draft else None,
            "mirror_future_self": draft.mirror_future_self if draft else None,
            "relevant_memory_note": draft.relevant_memory_note if draft else None,
            "compressed_truth": draft.compressed_truth if draft else None,
            "saveable_entry": draft.saveable_entry if draft else None,
            "mirror_text": _mirror_text_from_values(
                draft.mirror_control if draft else None,
                draft.mirror_distortion if draft else None,
                draft.mirror_avoidance if draft else None,
                draft.mirror_future_self if draft else None,
                draft.compressed_truth if draft else None,
            ),
            "mirror_generated_at": draft.mirror_generated_at if draft else None,
            "extracted_themes": draft.extracted_themes if draft else [],
            "mentioned_entities": draft.mentioned_entities if draft else [],
            "loop_tags": draft.loop_tags if draft else [],
            "confidence_score": draft.confidence_score if draft else None,
            "score_metadata": draft.score_metadata if draft else {},
        }

    def _build_entry_body(self, session: ConversationSession) -> str:
        lines = [
            f"Mode: {session.mode.value}",
            f"Lens: {session.lens.value}",
            f"Language: {session.preferred_language.value}",
            f"Thinker: {session.thinker or 'none'}",
            "",
        ]
        lines.extend(message.text for message in session.raw_user_messages)
        return "\n".join(lines).strip()

    def _run_migrations(self, connection: sqlite3.Connection) -> None:
        """Add newly introduced columns to existing SQLite files."""

        self._ensure_columns(connection, "sessions", SESSION_MIGRATION_COLUMNS)
        self._ensure_columns(connection, "journal_entries", ENTRY_MIGRATION_COLUMNS)

    def _ensure_columns(
        self,
        connection: sqlite3.Connection,
        table_name: str,
        columns: dict[str, str],
    ) -> None:
        existing = {
            row["name"]
            for row in connection.execute(f"PRAGMA table_info({table_name})").fetchall()
        }
        for column_name, column_type in columns.items():
            if column_name not in existing:
                connection.execute(
                    f"ALTER TABLE {table_name} ADD COLUMN {column_name} {column_type}"
                )
