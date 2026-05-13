"""Repository contract for memory storage backends."""

from __future__ import annotations

from datetime import datetime
from typing import Protocol

from denkraum.conversation.models import ConversationSession, RawUserMessage
from denkraum.memory.models import JournalEntry, SessionMessageRecord, SessionRecord


class MemoryRepository(Protocol):
    """Behavior required from a memory persistence backend."""

    def initialize(self) -> None:
        """Create any required persistence structures."""

    @property
    def supports_fts(self) -> bool:
        """Return whether the backend can use full-text search acceleration."""

    def create_session(self, session: ConversationSession) -> SessionRecord:
        """Persist a new session and return its stored record."""

    def update_session(self, session: ConversationSession) -> SessionRecord:
        """Persist the latest state of an existing session."""

    def append_message_to_session(
        self,
        session_id: int,
        message: RawUserMessage,
        role: str = "user",
    ) -> SessionMessageRecord:
        """Persist a new message inside an existing session."""

    def finalize_session(self, session: ConversationSession) -> JournalEntry:
        """Persist a completed session as a journal entry."""

    def store_mirror_for_entry(self, entry: JournalEntry) -> JournalEntry:
        """Persist mirror content updates for an existing journal entry."""

    def store_loop_annotations(self, entry: JournalEntry) -> JournalEntry:
        """Persist loop-tag and score metadata updates for an existing journal entry."""

    def fetch_recent_entries(self, user_id: int, limit: int = 10) -> list[JournalEntry]:
        """Return recent journal entries for a user."""

    def fetch_entry_by_id(self, entry_id: int) -> JournalEntry | None:
        """Return one journal entry by id."""

    def search_entries(
        self,
        keyword: str,
        *,
        user_id: int | None = None,
        limit: int = 10,
    ) -> list[JournalEntry]:
        """Search entries by keyword using FTS or a LIKE fallback."""

    def fetch_entries_by_date_range(
        self,
        user_id: int,
        start: datetime,
        end: datetime,
    ) -> list[JournalEntry]:
        """Return entries created inside a date range."""

    def fetch_entries_by_mode(
        self,
        user_id: int,
        mode: str,
        *,
        limit: int = 10,
    ) -> list[JournalEntry]:
        """Return recent entries matching a reflection mode."""

    def fetch_recent_entries_relevant_to_topic(
        self,
        user_id: int,
        topic: str,
        *,
        limit: int = 5,
    ) -> list[JournalEntry]:
        """Return recent entries relevant to a topic or phrase."""
