"""Memory recall and weekly meta-insight orchestration."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
import math
import re
from typing import Iterable, Sequence

from denkraum.conversation.models import ConversationSession, ReflectionDraft
from denkraum.conversation.modes import ConversationMode
from denkraum.insights.insight_composer import (
    InsightParseResult,
    StructuredInsight,
    compose_insight_from_response,
    safe_render_weekly_text,
)
from denkraum.language import SupportedLanguage
from denkraum.llm.base import BaseLLMAdapter, ChatMessage, LLMRequest, MessageRole, ResponseFormatHint
from denkraum.memory.models import JournalEntry, MemoryEntry
from denkraum.memory.repository import MemoryRepository

TOKEN_RE = re.compile(r"[a-zA-Z]{3,}")
STOPWORDS = {
    "about",
    "after",
    "again",
    "because",
    "between",
    "could",
    "felt",
    "from",
    "have",
    "into",
    "just",
    "keep",
    "more",
    "much",
    "not",
    "only",
    "really",
    "still",
    "that",
    "the",
    "them",
    "then",
    "there",
    "this",
    "want",
    "with",
    "would",
}
MIN_RECALL_SCORE = 0.14
MIN_WEEKLY_MESSAGES = 2


@dataclass(frozen=True, slots=True)
class RecallCandidate:
    """One ranked memory candidate."""

    entry: JournalEntry
    score: float
    reasons: tuple[str, ...]
    matched_terms: tuple[str, ...]
    recency_weight: float

    def short_note(self) -> str:
        """Return a short Telegram-ready note for one recalled entry."""

        note = self.entry.summary or self.entry.hidden_thesis or self.entry.body
        note = " ".join(note.strip().split())
        if len(note) > 180:
            note = note[:177].rstrip() + "..."
        return note


@dataclass(frozen=True, slots=True)
class RecallResult:
    """Ranked memory recall output for one current theme."""

    query: str
    candidates: tuple[RecallCandidate, ...]
    trace: dict[str, object] = field(default_factory=dict)

    @property
    def top_candidate(self) -> RecallCandidate | None:
        return self.candidates[0] if self.candidates else None

    def render_top_card(self, *, language: SupportedLanguage = SupportedLanguage.EN) -> str:
        """Render the strongest recalled note in a compact Telegram format."""

        top = self.top_candidate
        if top is None:
            return (
                "Relevante Erinnerung\nNoch sticht keine fruhere Notiz klar hervor."
                if language is SupportedLanguage.DE
                else "Relevant memory\nNo clearly relevant earlier note stands out yet."
            )
        date_label = top.entry.created_at.astimezone(UTC).date().isoformat()
        title = "Relevante Erinnerung" if language is SupportedLanguage.DE else "Relevant memory"
        return f"{title}\n{date_label} | {top.entry.mode} | {top.entry.lens}\n{top.short_note()}"


@dataclass(frozen=True, slots=True)
class WeeklyReportResult:
    """A compact weekly meta-insight and its recall context."""

    insight: StructuredInsight
    text: str
    recall: RecallResult
    recovered: bool = False
    error: str | None = None


def select_relevant_memories(
    memories: list[MemoryEntry],
    limit: int,
    *,
    query_text: str = "",
    mode: str | None = None,
    lens: str | None = None,
    now: datetime | None = None,
) -> list[MemoryEntry]:
    """Return the most relevant memories instead of merely the most recent."""

    ranked = rank_relevant_memories(
        memories=memories,
        query_text=query_text,
        mode=mode,
        lens=lens,
        now=now,
    )
    return [candidate.entry for candidate in ranked[:limit]]


def rank_relevant_memories(
    *,
    memories: Sequence[MemoryEntry],
    query_text: str,
    mode: str | None = None,
    lens: str | None = None,
    now: datetime | None = None,
) -> list[RecallCandidate]:
    """Score memories using overlap, context, and recency."""

    current_time = now or datetime.now(UTC)
    query_tokens = _tokenize(query_text)
    ranked: list[RecallCandidate] = []
    for memory in memories:
        candidate = _score_memory(
            memory=memory,
            query_tokens=query_tokens,
            mode=mode,
            lens=lens,
            now=current_time,
        )
        if candidate is not None:
            ranked.append(candidate)
    ranked.sort(key=lambda item: item.score, reverse=True)
    return ranked


class MemoryRecallService:
    """Retrieve the few past notes that matter now."""

    def __init__(
        self,
        *,
        repository: MemoryRepository,
        pool_limit: int = 24,
    ) -> None:
        self.repository = repository
        self.pool_limit = pool_limit

    def recall_for_session(
        self,
        session: ConversationSession,
        *,
        limit: int = 3,
    ) -> RecallResult:
        """Recall relevant saved entries for the current session material."""

        query = _build_session_query(session)
        return self.recall_for_theme(
            user_id=session.user_id,
            query_text=query,
            mode=session.mode.value,
            lens=session.lens.value,
            limit=limit,
            exclude_entry_id=session.finalized_entry_id,
        )

    def recall_for_theme(
        self,
        *,
        user_id: int,
        query_text: str,
        mode: str | None = None,
        lens: str | None = None,
        limit: int = 3,
        exclude_entry_id: int | None = None,
    ) -> RecallResult:
        """Recall the most relevant memories for an explicit theme or phrase."""

        memories = self.repository.fetch_recent_entries(user_id=user_id, limit=self.pool_limit)
        if exclude_entry_id is not None:
            memories = [memory for memory in memories if memory.entry_id != exclude_entry_id]
        ranked = rank_relevant_memories(
            memories=memories,
            query_text=query_text,
            mode=mode,
            lens=lens,
        )
        trimmed = tuple(ranked[:limit])
        return RecallResult(
            query=query_text,
            candidates=trimmed,
            trace={
                "query_tokens": sorted(_tokenize(query_text)),
                "candidate_entry_ids": [candidate.entry.entry_id for candidate in trimmed],
            },
        )

    def apply_top_memory_to_session(self, session: ConversationSession) -> RecallResult:
        """Persist the top recalled memory note into the current session draft."""

        result = self.recall_for_session(session, limit=3)
        top = result.top_candidate
        if top is None:
            return result
        draft = session.reflection_draft or ReflectionDraft()
        draft.relevant_memory_note = top.short_note()
        metadata = dict(draft.score_metadata)
        metadata["memory_recall"] = result.trace
        draft.score_metadata = metadata
        draft.updated_at = session.updated_at
        session.reflection_draft = draft
        self.repository.update_session(session)
        return result


class WeeklyInsightService:
    """Generate compact weekly meta-insights using recall plus synthesis."""

    def __init__(
        self,
        *,
        adapter: BaseLLMAdapter,
        repository: MemoryRepository,
        recall_service: MemoryRecallService,
    ) -> None:
        self.adapter = adapter
        self.repository = repository
        self.recall_service = recall_service

    async def generate_for_session(self, session: ConversationSession) -> WeeklyReportResult:
        """Generate and persist a weekly report for the current weekly session."""

        if session.mode is not ConversationMode.WEEKLY or session.message_count < MIN_WEEKLY_MESSAGES:
            empty = RecallResult(query="", candidates=())
            fallback = StructuredInsight(
                weekly_meta_insight="The weekly material is still too thin for a useful meta-view."
            )
            text = (
                "Wochenblick\nDas Wochenmaterial ist noch zu dunn fur eine brauchbare Meta-Ansicht."
                if session.preferred_language is SupportedLanguage.DE
                else "Weekly view\nThe weekly material is still too thin for a useful meta-view."
            )
            return WeeklyReportResult(
                insight=fallback,
                text=text,
                recall=empty,
                recovered=True,
                error="insufficient_material",
            )

        recall = self.recall_service.apply_top_memory_to_session(session)
        recent_entries = self._recent_week_window(session.user_id)
        response = await self.adapter.generate(
            self._build_weekly_request(session=session, recall=recall, recent_entries=recent_entries)
        )
        parsed = compose_insight_from_response(response)
        insight = parsed.insight if not parsed.recovered or parsed.insight.weekly_meta_insight else _weekly_fallback(session, recall, recent_entries)
        if parsed.recovered and not parsed.insight.weekly_meta_insight:
            insight = _weekly_fallback(session, recall, recent_entries)
        self._apply_to_session(session, insight, recall)
        parse_result = InsightParseResult(insight=insight, recovered=parsed.recovered, error=parsed.error)
        return WeeklyReportResult(
            insight=insight,
            text=safe_render_weekly_text(parse_result, language=session.preferred_language),
            recall=recall,
            recovered=parsed.recovered,
            error=parsed.error,
        )

    def _recent_week_window(self, user_id: int) -> list[JournalEntry]:
        entries = self.repository.fetch_recent_entries(user_id=user_id, limit=12)
        if not entries:
            return []
        newest = max(entry.created_at for entry in entries)
        cutoff = newest - timedelta(days=7)
        return [entry for entry in entries if entry.created_at >= cutoff][:8]

    def _build_weekly_request(
        self,
        *,
        session: ConversationSession,
        recall: RecallResult,
        recent_entries: Sequence[JournalEntry],
    ) -> LLMRequest:
        recent_block = "\n".join(
            f"- {entry.created_at.date().isoformat()} | {entry.summary or entry.hidden_thesis or entry.body[:120]}"
            for entry in recent_entries[:6]
        ) or "- none"
        recall_block = "\n".join(
            f"- {candidate.short_note()}"
            for candidate in recall.candidates[:3]
        ) or "- none"
        session_block = "\n".join(f"- {message.text}" for message in session.raw_user_messages) or "- none"
        return LLMRequest(
            system_prompt=(
                "You are Denkraum. Compose a weekly meta-insight in calm, precise language. "
                "Be reflective, unsentimental, and useful. Return JSON only."
            ),
            conversation_messages=[
                ChatMessage(
                    role=MessageRole.USER,
                    content=(
                        "Current weekly material:\n"
                        f"{session_block}\n\n"
                        "Relevant recalled notes:\n"
                        f"{recall_block}\n\n"
                        "Recent entries from the week:\n"
                        f"{recent_block}\n\n"
                        "Return fields when possible: recurring_tensions, unfinished_questions, "
                        "repeated_emotional_signatures, unwritten_sentence, weekly_meta_insight, "
                        "relevant_memory_note, final_insight, compressed_truth, saveable_entry."
                    ),
                )
            ],
            temperature=0.3,
            max_tokens=500,
            response_format_hint=ResponseFormatHint.JSON,
        )

    def _apply_to_session(
        self,
        session: ConversationSession,
        insight: StructuredInsight,
        recall: RecallResult,
    ) -> None:
        draft = session.reflection_draft or ReflectionDraft()
        draft.summary = insight.weekly_meta_insight or insight.final_insight or draft.summary
        draft.insight_text = insight.saveable_entry or insight.weekly_meta_insight or draft.insight_text
        draft.relevant_memory_note = insight.relevant_memory_note or draft.relevant_memory_note
        draft.compressed_truth = insight.compressed_truth or draft.compressed_truth
        draft.saveable_entry = insight.saveable_entry or draft.saveable_entry
        metadata = dict(draft.score_metadata)
        metadata["memory_recall"] = recall.trace
        metadata["weekly_report"] = {
            "recurring_tensions": insight.recurring_tensions,
            "unfinished_questions": insight.unfinished_questions,
            "repeated_emotional_signatures": insight.repeated_emotional_signatures,
            "unwritten_sentence": insight.unwritten_sentence,
        }
        draft.score_metadata = metadata
        draft.updated_at = session.updated_at
        session.reflection_draft = draft
        self.repository.update_session(session)


def _score_memory(
    *,
    memory: MemoryEntry,
    query_tokens: set[str],
    mode: str | None,
    lens: str | None,
    now: datetime,
) -> RecallCandidate | None:
    body_tokens = _tokenize(memory.body)
    summary_tokens = _tokenize(" ".join(part for part in (memory.summary, memory.hidden_thesis) if part))
    theme_tokens = _tokenize(" ".join(memory.extracted_themes))
    if not query_tokens:
        query_tokens = summary_tokens or body_tokens

    matched_terms = tuple(sorted(query_tokens & (body_tokens | summary_tokens | theme_tokens)))
    keyword_overlap = _overlap_ratio(query_tokens, body_tokens)
    summary_overlap = _overlap_ratio(query_tokens, summary_tokens)
    theme_overlap = _overlap_ratio(query_tokens, theme_tokens)
    recency_weight = _recency_weight(memory.created_at, now)
    mode_bonus = 0.05 if mode and memory.mode == mode else 0.0
    lens_bonus = 0.03 if lens and memory.lens == lens else 0.0
    score = (
        keyword_overlap * 0.38
        + summary_overlap * 0.28
        + theme_overlap * 0.18
        + recency_weight * 0.11
        + mode_bonus
        + lens_bonus
    )
    if score < MIN_RECALL_SCORE:
        return None
    reasons: list[str] = []
    if keyword_overlap > 0:
        reasons.append("keyword overlap")
    if summary_overlap > 0:
        reasons.append("summary overlap")
    if theme_overlap > 0:
        reasons.append("theme overlap")
    if mode_bonus:
        reasons.append("same mode")
    if lens_bonus:
        reasons.append("same lens")
    return RecallCandidate(
        entry=memory,
        score=round(score, 3),
        reasons=tuple(reasons),
        matched_terms=matched_terms,
        recency_weight=round(recency_weight, 3),
    )


def _tokenize(text: str) -> set[str]:
    tokens: set[str] = set()
    for raw_token in TOKEN_RE.findall(text):
        token = raw_token.lower()
        if token in STOPWORDS:
            continue
        tokens.add(token)
        normalized = _normalize_token_variant(token)
        if normalized is not None and normalized not in STOPWORDS:
            tokens.add(normalized)
    return tokens


def _normalize_token_variant(token: str) -> str | None:
    if len(token) > 5 and token.endswith("ing"):
        return token[:-3]
    if len(token) > 4 and token.endswith("ed"):
        return token[:-2]
    return None


def _overlap_ratio(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / len(left)


def _recency_weight(created_at: datetime, now: datetime) -> float:
    age_days = max((now - created_at).total_seconds() / 86400.0, 0.0)
    return math.exp(-age_days / 21.0)


def _build_session_query(session: ConversationSession) -> str:
    parts = [message.text for message in session.raw_user_messages[-4:]]
    if session.reflection_draft and session.reflection_draft.summary:
        parts.append(session.reflection_draft.summary)
    return "\n".join(parts).strip()


def _weekly_fallback(
    session: ConversationSession,
    recall: RecallResult,
    recent_entries: Sequence[JournalEntry],
) -> StructuredInsight:
    tokens = _tokenize(" ".join(message.text for message in session.raw_user_messages))
    emotional = sorted(token for token in tokens if token in {"pressure", "guilt", "delay", "avoidance", "resentment", "uncertainty"})
    emotional_line = ", ".join(emotional[:4]) if emotional else "pressure and hesitation"
    top_memory = recall.top_candidate.short_note() if recall.top_candidate else None
    weekly_meta = (
        "The week shows movement, but not resolution: the same tension keeps returning in slightly different clothes."
    )
    unwritten = (
        "You keep hoping that another pass through the same tension will make the consequence easier, but it usually only makes it later."
    )
    if recent_entries and any(entry.hidden_thesis for entry in recent_entries):
        weekly_meta = "Across the week, clarity kept appearing before action did."
    return StructuredInsight(
        recurring_tensions="Relief versus consequence keeps returning as the central tension.",
        unfinished_questions="What are you still postponing because you want a cleaner emotional outcome first?",
        repeated_emotional_signatures=emotional_line,
        unwritten_sentence=unwritten,
        weekly_meta_insight=weekly_meta,
        relevant_memory_note=top_memory,
        compressed_truth="The week repeated a known tension more than it resolved one.",
        saveable_entry=weekly_meta,
        final_insight=weekly_meta,
    )
