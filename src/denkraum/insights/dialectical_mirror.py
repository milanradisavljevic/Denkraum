"""Dialectical Mirror generation, formatting, and orchestration."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Sequence

from denkraum.conversation.models import ConversationSession, ReflectionDraft
from denkraum.conversation.modes import ConversationMode
from denkraum.conversation.prompts import (
    build_mirror_llm_request_for_entry,
    build_mirror_llm_request_for_session,
)
from denkraum.insights.insight_composer import StructuredInsight, compose_insight_from_response
from denkraum.insights.mirror_formatter import format_mirror_for_storage, format_mirror_for_telegram
from denkraum.insights.signal import has_enough_reflective_signal
from denkraum.language import SupportedLanguage
from denkraum.llm.base import BaseLLMAdapter
from denkraum.memory.models import JournalEntry
from denkraum.memory.repository import MemoryRepository


MIN_MESSAGES_FOR_MIRROR: dict[ConversationMode, int] = {
    ConversationMode.QUICK: 1,
    ConversationMode.DEEP: 2,
    ConversationMode.WEEKLY: 2,
}


@dataclass(frozen=True, slots=True)
class DialecticalMirror:
    """The four-mirror output that defines Denkraum's signature feature."""

    control: str
    distortion: str
    avoidance: str
    future_self_72h: str
    relevant_memory_note: str | None = None
    compressed_truth: str | None = None
    generated_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    @classmethod
    def from_structured_insight(cls, insight: StructuredInsight) -> "DialecticalMirror":
        """Build a mirror object from structured model output with graceful fallbacks."""

        fallback = insight.final_insight or insight.saveable_entry or "The material is not yet sharp enough."
        return cls(
            control=insight.mirror_control or "The controllable part has not been stated sharply enough yet.",
            distortion=insight.mirror_distortion or fallback,
            avoidance=insight.mirror_avoidance or fallback,
            future_self_72h=insight.mirror_future_self or "Bring one more concrete fact, then ask again.",
            relevant_memory_note=insight.relevant_memory_note,
            compressed_truth=insight.compressed_truth,
            generated_at=datetime.now(UTC),
        )

    def render_text(self, *, language: SupportedLanguage = SupportedLanguage.EN) -> str:
        """Render the mirror as concise Telegram-ready text."""

        return format_mirror_for_telegram(self, language=language)


@dataclass(frozen=True, slots=True)
class MirrorResult:
    """Outcome of a mirror generation attempt."""

    ok: bool
    text: str
    mirror: DialecticalMirror | None = None
    source: str | None = None
    recovered: bool = False
    error: str | None = None


def can_generate_mirror_from_session(session: ConversationSession | None) -> bool:
    """Return whether the current session has enough material for a useful mirror."""

    if session is None:
        return False
    required = MIN_MESSAGES_FOR_MIRROR.get(session.mode, 2)
    if session.message_count < required:
        return False
    text = "\n".join(message.text for message in session.raw_user_messages)
    return has_enough_reflective_signal(text, min_words=18)


def build_dialectical_questions(text: str) -> list[str]:
    """Return seed questions for a dialectical pass before full mirror generation exists."""

    if not text.strip():
        return []
    return [
        "What are you taking for granted here?",
        "Which part of this position might its strongest critic reject first?",
    ]


def update_reflection_draft_with_mirror(
    draft: ReflectionDraft | None,
    mirror: DialecticalMirror,
) -> ReflectionDraft:
    """Merge a generated mirror into the existing reflection draft."""

    base = draft or ReflectionDraft()
    base.mirror_control = mirror.control
    base.mirror_distortion = mirror.distortion
    base.mirror_avoidance = mirror.avoidance
    base.mirror_future_self = mirror.future_self_72h
    base.relevant_memory_note = mirror.relevant_memory_note
    base.compressed_truth = mirror.compressed_truth
    base.mirror_generated_at = mirror.generated_at
    base.updated_at = mirror.generated_at
    return base


class DialecticalMirrorService:
    """Generate and persist Dialectical Mirror output for sessions or entries."""

    def __init__(
        self,
        *,
        adapter: BaseLLMAdapter,
        repository: MemoryRepository,
    ) -> None:
        self.adapter = adapter
        self.repository = repository

    async def generate_for_session(self, session: ConversationSession) -> MirrorResult:
        """Generate a mirror for the active session when enough material exists."""

        if not can_generate_mirror_from_session(session):
            return MirrorResult(
                ok=False,
                text="There is not enough material for a useful mirror yet.",
                source="session",
                error="insufficient_material",
            )

        memories = self._relevant_memories_for_session(session)
        request = build_mirror_llm_request_for_session(
            session=session,
            relevant_memories=memories,
        )
        response = await self.adapter.generate(request)
        if response.error:
            return MirrorResult(
                ok=False,
                text=f"Dialectical Mirror is unavailable right now.\nModel error: {response.error}",
                source="session",
                recovered=True,
                error=response.error,
            )
        parsed = compose_insight_from_response(response)
        mirror = DialecticalMirror.from_structured_insight(parsed.insight)
        session.reflection_draft = update_reflection_draft_with_mirror(session.reflection_draft, mirror)
        self.repository.update_session(session)
        return MirrorResult(
            ok=True,
            text=mirror.render_text(),
            mirror=mirror,
            source="session",
            recovered=parsed.recovered,
            error=parsed.error,
        )

    async def generate_for_entry(self, entry: JournalEntry) -> MirrorResult:
        """Generate a mirror for an already saved journal entry."""

        request = build_mirror_llm_request_for_entry(
            entry=entry,
            relevant_memories=self._relevant_memories_for_entry(entry),
        )
        response = await self.adapter.generate(request)
        if response.error:
            return MirrorResult(
                ok=False,
                text=f"Dialectical Mirror is unavailable right now.\nModel error: {response.error}",
                source="entry",
                recovered=True,
                error=response.error,
            )
        parsed = compose_insight_from_response(response)
        mirror = DialecticalMirror.from_structured_insight(parsed.insight)
        updated_entry = JournalEntry(
            entry_id=entry.entry_id,
            session_id=entry.session_id,
            user_id=entry.user_id,
            mode=entry.mode,
            lens=entry.lens,
            preferred_language=entry.preferred_language,
            thinker=entry.thinker,
            body=entry.body,
            summary=entry.summary,
            hidden_thesis=entry.hidden_thesis,
            insight_text=entry.insight_text,
            clarifying_question_1=entry.clarifying_question_1,
            clarifying_question_2=entry.clarifying_question_2,
            mirror_control=mirror.control,
            mirror_distortion=mirror.distortion,
            mirror_avoidance=mirror.avoidance,
            mirror_future_self=mirror.future_self_72h,
            relevant_memory_note=mirror.relevant_memory_note,
            compressed_truth=mirror.compressed_truth,
            saveable_entry=entry.saveable_entry,
            mirror_text=format_mirror_for_storage(mirror),
            mirror_generated_at=mirror.generated_at,
            extracted_themes=entry.extracted_themes,
            mentioned_entities=entry.mentioned_entities,
            loop_tags=entry.loop_tags,
            confidence_score=entry.confidence_score,
            score_metadata=entry.score_metadata,
            created_at=entry.created_at,
            updated_at=mirror.generated_at,
        )
        self.repository.store_mirror_for_entry(updated_entry)
        return MirrorResult(
            ok=True,
            text=mirror.render_text(),
            mirror=mirror,
            source="entry",
            recovered=parsed.recovered,
            error=parsed.error,
        )

    def _relevant_memories_for_session(self, session: ConversationSession) -> Sequence[JournalEntry]:
        topic = self._topic_from_session(session)
        if not topic:
            return ()
        return self.repository.fetch_recent_entries_relevant_to_topic(
            user_id=session.user_id,
            topic=topic,
            limit=3,
        )

    def _relevant_memories_for_entry(self, entry: JournalEntry) -> Sequence[JournalEntry]:
        topic = entry.summary or entry.hidden_thesis or entry.body[:120]
        return self.repository.fetch_recent_entries_relevant_to_topic(
            user_id=entry.user_id,
            topic=topic,
            limit=3,
        )

    def _topic_from_session(self, session: ConversationSession) -> str:
        if session.reflection_draft and session.reflection_draft.summary:
            return session.reflection_draft.summary
        if session.raw_user_messages:
            return session.raw_user_messages[-1].text
        return ""
