"""Persistent memory models stored in SQLite."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any


@dataclass(slots=True)
class SessionRecord:
    """Persistent representation of a conversation session."""

    user_id: int
    mode: str
    lens: str
    preferred_language: str
    state: str
    thinker: str | None
    started_at: datetime
    updated_at: datetime
    clarification_started: bool = False
    has_saveable_reflection_draft: bool = False
    last_user_message_at: datetime | None = None
    completed_at: datetime | None = None
    cancelled_at: datetime | None = None
    generated_summary: str | None = None
    generated_hidden_thesis: str | None = None
    generated_insight_text: str | None = None
    generated_clarifying_question_1: str | None = None
    generated_clarifying_question_2: str | None = None
    mirror_control: str | None = None
    mirror_distortion: str | None = None
    mirror_avoidance: str | None = None
    mirror_future_self: str | None = None
    relevant_memory_note: str | None = None
    compressed_truth: str | None = None
    saveable_entry: str | None = None
    mirror_text: str | None = None
    mirror_generated_at: datetime | None = None
    extracted_themes: list[str] = field(default_factory=list)
    mentioned_entities: list[str] = field(default_factory=list)
    loop_tags: list[str] = field(default_factory=list)
    confidence_score: float | None = None
    score_metadata: dict[str, Any] = field(default_factory=dict)
    session_id: int | None = None


@dataclass(slots=True)
class SessionMessageRecord:
    """Persistent representation of one session message."""

    session_id: int
    role: str
    body: str
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    message_id: int | None = None


@dataclass(slots=True)
class JournalEntry:
    """Finalized journal entry derived from a reflective session."""

    user_id: int
    body: str
    mode: str
    lens: str
    preferred_language: str = "de"
    thinker: str | None = None
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    summary: str | None = None
    hidden_thesis: str | None = None
    insight_text: str | None = None
    clarifying_question_1: str | None = None
    clarifying_question_2: str | None = None
    mirror_control: str | None = None
    mirror_distortion: str | None = None
    mirror_avoidance: str | None = None
    mirror_future_self: str | None = None
    relevant_memory_note: str | None = None
    compressed_truth: str | None = None
    saveable_entry: str | None = None
    mirror_text: str | None = None
    mirror_generated_at: datetime | None = None
    extracted_themes: list[str] = field(default_factory=list)
    mentioned_entities: list[str] = field(default_factory=list)
    loop_tags: list[str] = field(default_factory=list)
    confidence_score: float | None = None
    score_metadata: dict[str, Any] = field(default_factory=dict)
    session_id: int | None = None
    entry_id: int | None = None


MemoryEntry = JournalEntry
