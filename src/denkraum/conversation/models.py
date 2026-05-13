"""Conversation data models for the Denkraum session lifecycle."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from denkraum.conversation.modes import ConversationMode, PhilosophicalLens
from denkraum.language import SupportedLanguage


def utc_now() -> datetime:
    """Return a timezone-aware UTC timestamp."""

    return datetime.now(UTC)


class SessionState(StrEnum):
    """Explicit lifecycle states for a reflective session."""

    IDLE = "idle"
    CAPTURING = "capturing"
    CLARIFYING = "clarifying"
    REFLECTING = "reflecting"
    READY_TO_SAVE = "ready_to_save"
    COMPLETED = "completed"
    CANCELLED = "cancelled"

    @property
    def is_terminal(self) -> bool:
        """Return whether the state ends the current session lifecycle."""

        return self in {self.COMPLETED, self.CANCELLED}


class SessionAction(StrEnum):
    """High-level actions emitted by the session manager."""

    SESSION_STARTED = "session_started"
    MODE_PROMPTED = "mode_prompted"
    MODE_UPDATED = "mode_updated"
    LENS_UPDATED = "lens_updated"
    THINKER_UPDATED = "thinker_updated"
    MESSAGE_CAPTURED = "message_captured"
    CLARIFICATION_REQUESTED = "clarification_requested"
    REFLECTION_ADVANCED = "reflection_advanced"
    READY_TO_SAVE = "ready_to_save"
    SAVED = "saved"
    CANCELLED = "cancelled"
    RESET = "reset"
    STATUS = "status"
    NOOP = "noop"


@dataclass(slots=True)
class RawUserMessage:
    """One raw user message captured inside a reflective session."""

    text: str
    created_at: datetime = field(default_factory=utc_now)


@dataclass(slots=True)
class ReflectionDraft:
    """Minimal placeholder draft that can later be replaced by real synthesis."""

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
    extracted_themes: list[str] = field(default_factory=list)
    mentioned_entities: list[str] = field(default_factory=list)
    loop_tags: list[str] = field(default_factory=list)
    confidence_score: float | None = None
    score_metadata: dict[str, Any] = field(default_factory=dict)
    mirror_generated_at: datetime | None = None
    created_at: datetime = field(default_factory=utc_now)
    updated_at: datetime = field(default_factory=utc_now)

    @property
    def content(self) -> str:
        """Return the primary draft text used by older call sites."""

        return self.insight_text or self.summary or ""


@dataclass(slots=True)
class ConversationSession:
    """Inspectable session state for one user's reflective flow."""

    user_id: int
    mode: ConversationMode
    lens: PhilosophicalLens
    preferred_language: SupportedLanguage = SupportedLanguage.DE
    thinker: str | None = None
    persistent_session_id: int | None = None
    finalized_entry_id: int | None = None
    state: SessionState = SessionState.IDLE
    raw_user_messages: list[RawUserMessage] = field(default_factory=list)
    clarification_started: bool = False
    has_saveable_reflection_draft: bool = False
    reflection_draft: ReflectionDraft | None = None
    started_at: datetime = field(default_factory=utc_now)
    updated_at: datetime = field(default_factory=utc_now)
    last_user_message_at: datetime | None = None
    completed_at: datetime | None = None
    cancelled_at: datetime | None = None

    @property
    def message_count(self) -> int:
        """Return the number of raw user messages captured so far."""

        return len(self.raw_user_messages)

    def snapshot(self) -> dict[str, Any]:
        """Return a compact inspectable representation for logging or handlers."""

        return {
            "user_id": self.user_id,
            "mode": self.mode.value,
            "lens": self.lens.value,
            "preferred_language": self.preferred_language.value,
            "thinker": self.thinker,
            "persistent_session_id": self.persistent_session_id,
            "finalized_entry_id": self.finalized_entry_id,
            "state": self.state.value,
            "message_count": self.message_count,
            "clarification_started": self.clarification_started,
            "has_saveable_reflection_draft": self.has_saveable_reflection_draft,
            "started_at": self.started_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
            "last_user_message_at": (
                self.last_user_message_at.isoformat()
                if self.last_user_message_at is not None
                else None
            ),
            "completed_at": self.completed_at.isoformat() if self.completed_at is not None else None,
            "cancelled_at": self.cancelled_at.isoformat() if self.cancelled_at is not None else None,
        }


@dataclass(slots=True)
class SessionResponse:
    """Renderable result object returned from session orchestration."""

    action: SessionAction
    text: str
    state: SessionState
    session: ConversationSession | None = None
    follow_up_prompt: str | None = None
    session_was_created: bool = False

    @property
    def render_text(self) -> str:
        """Return the Telegram-friendly text representation."""

        if self.follow_up_prompt and self.text:
            return f"{self.text}\n\n{self.follow_up_prompt}"
        return self.follow_up_prompt or self.text
