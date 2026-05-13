"""Loop detection across saved journal entries."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Iterable

from denkraum.language import SupportedLanguage
from denkraum.llm.base import BaseLLMAdapter, ChatMessage, LLMRequest, MessageRole, ResponseFormatHint
from denkraum.memory.models import JournalEntry
from denkraum.memory.repository import MemoryRepository

MIN_ENTRIES_FOR_LOOP_ANALYSIS = 3
LOOP_CONFIDENCE_THRESHOLD = 0.72

_STAGE_MARKERS: dict[str, tuple[str, ...]] = {
    "expectation": ("expect", "hoped", "hope", "imagined", "thought it would"),
    "disappointment": ("disappoint", "let down", "frustrat", "didn't happen", "failed"),
    "withdrawal": ("withdraw", "pulled back", "retreat", "shut down", "closed off"),
    "self_blame": ("my fault", "self-blame", "blame myself", "ashamed", "I failed"),
    "avoidance": ("avoid", "avoiding", "sidestep", "look away", "not face", "procrastinat"),
    "delay": ("delay", "delaying", "postpone", "later", "not yet", "waited"),
    "pressure": ("pressure", "stress", "urgent", "overdue", "deadline", "spike"),
    "regret": ("regret", "wish I had", "should have", "too late", "aftermath"),
    "longing": ("longing", "want", "wanted", "miss", "hope for", "wish"),
    "ambiguity": ("unclear", "uncertain", "mixed", "ambiguous", "not sure"),
    "rationalization": ("justify", "rationaliz", "excuse", "tell myself", "explained away"),
    "renewed_hope": ("maybe this time", "hope again", "try again", "new chance", "renewed"),
}


@dataclass(frozen=True, slots=True)
class LoopPatternDefinition:
    """A structural loop pattern that can be matched across entries."""

    key: str
    label: str
    stages: tuple[str, ...]
    heuristic_summary: str


@dataclass(frozen=True, slots=True)
class EntryLoopEvidence:
    """Loop-relevant tags extracted from one entry."""

    entry_id: int
    created_at: datetime
    excerpt: str
    stage_tags: frozenset[str]
    existing_loop_tags: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class LoopInsight:
    """One meaningful loop inferred from prior entries."""

    key: str
    label: str
    description: str
    confidence: float
    supporting_entry_ids: tuple[int, ...]
    matched_stages: tuple[str, ...]
    evidence_count: int
    signal_strength: str
    metadata: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class LoopDetectionResult:
    """Result of loop detection for one user's stored entries."""

    loops: tuple[LoopInsight, ...]
    analyzed_entries: int
    surfaced: bool
    recovered: bool = False
    error: str | None = None

    def render_text(self, *, language: SupportedLanguage = SupportedLanguage.EN) -> str:
        """Render the strongest loop findings for Telegram."""

        if not self.loops:
            return (
                "Schleifen\nNoch ist kein tragfahiges wiederkehrendes Muster sichtbar."
                if language is SupportedLanguage.DE
                else "Loops\nNo meaningful recurring pattern is visible yet."
            )

        lines = ["Schleifen", ""] if language is SupportedLanguage.DE else ["Loops", ""]
        for index, loop in enumerate(self.loops, start=1):
            lines.append(f"{index}. {loop.label}")
            lines.append(loop.description)
            lines.append(
                (
                    f"Signal: {loop.signal_strength} uber {len(loop.supporting_entry_ids)} Eintrage."
                    if language is SupportedLanguage.DE
                    else f"Signal: {loop.signal_strength} across {len(loop.supporting_entry_ids)} entries."
                )
            )
            lines.append("")
        return "\n".join(lines).strip()


LOOP_PATTERNS: tuple[LoopPatternDefinition, ...] = (
    LoopPatternDefinition(
        key="avoidance_delay_pressure_regret",
        label="Avoidance -> delay -> pressure -> regret",
        stages=("avoidance", "delay", "pressure", "regret"),
        heuristic_summary=(
            "A recurring loop is visible: avoidance buys brief relief, delay turns that relief into "
            "pressure, and the pressure ends in regret."
        ),
    ),
    LoopPatternDefinition(
        key="expectation_disappointment_withdrawal_self_blame",
        label="Expectation -> disappointment -> withdrawal -> self-blame",
        stages=("expectation", "disappointment", "withdrawal", "self_blame"),
        heuristic_summary=(
            "The pattern looks familiar: hope rises, reality disappoints it, contact shrinks, "
            "and the ending lands back on self-blame."
        ),
    ),
    LoopPatternDefinition(
        key="longing_ambiguity_rationalization_renewed_hope",
        label="Longing -> ambiguity -> rationalization -> renewed hope",
        stages=("longing", "ambiguity", "rationalization", "renewed_hope"),
        heuristic_summary=(
            "Desire keeps surviving uncertainty by explaining it away, which resets hope instead "
            "of resolving the underlying ambiguity."
        ),
    ),
)


def detect_loops(text: str) -> list[str]:
    """Return stage tags for one freeform text sample."""

    return sorted(extract_stage_tags(text))


def extract_stage_tags(text: str) -> set[str]:
    """Extract stage tags from one piece of entry text."""

    lowered = text.lower()
    return {
        stage
        for stage, markers in _STAGE_MARKERS.items()
        if any(marker in lowered for marker in markers)
    }


class LoopDetectorService:
    """Detect recurring loop structures across stored entries."""

    def __init__(
        self,
        *,
        adapter: BaseLLMAdapter,
        repository: MemoryRepository,
    ) -> None:
        self.adapter = adapter
        self.repository = repository

    async def detect_for_user(self, user_id: int, *, limit: int = 12) -> LoopDetectionResult:
        """Detect meaningful loops from a user's recent saved entries."""

        entries = self.repository.fetch_recent_entries(user_id=user_id, limit=limit)
        if len(entries) < MIN_ENTRIES_FOR_LOOP_ANALYSIS:
            return LoopDetectionResult(
                loops=(),
                analyzed_entries=len(entries),
                surfaced=False,
                error="insufficient_history",
            )

        evidence = build_entry_evidence(entries)
        candidates = [self._score_pattern(pattern, evidence) for pattern in LOOP_PATTERNS]
        surfaced = [candidate for candidate in candidates if candidate is not None]
        if not surfaced:
            return LoopDetectionResult(
                loops=(),
                analyzed_entries=len(entries),
                surfaced=False,
            )

        top_loops = tuple(sorted(surfaced, key=lambda item: item.confidence, reverse=True)[:2])
        synthesized = await self._synthesize_loop_descriptions(top_loops, evidence)
        await self._persist_loop_tags(entries, top_loops)
        return LoopDetectionResult(
            loops=synthesized,
            analyzed_entries=len(entries),
            surfaced=True,
        )

    def _score_pattern(
        self,
        pattern: LoopPatternDefinition,
        evidence: list[EntryLoopEvidence],
    ) -> LoopInsight | None:
        ordered = sorted(evidence, key=lambda item: item.created_at)
        stage_matches: list[tuple[str, int]] = []
        stage_hits = 0
        cursor = 0
        for stage in pattern.stages:
            hit_index = None
            for index in range(cursor, len(ordered)):
                if stage in ordered[index].stage_tags:
                    hit_index = index
                    stage_matches.append((stage, ordered[index].entry_id))
                    cursor = index
                    break
            if hit_index is None:
                break

        if len(stage_matches) < len(pattern.stages):
            return None

        supporting_entry_ids = tuple(dict.fromkeys(entry_id for _, entry_id in stage_matches))
        if len(supporting_entry_ids) < 3:
            return None

        relevant_stages = set(pattern.stages)
        total_hits = sum(len(item.stage_tags & relevant_stages) for item in ordered)
        coverage_score = len(stage_matches) / len(pattern.stages)
        distinct_entry_score = min(len(supporting_entry_ids) / len(pattern.stages), 1.0)
        recurrence_score = min(total_hits / (len(pattern.stages) + 1), 1.0)
        confidence = round(
            coverage_score * 0.5 + distinct_entry_score * 0.25 + recurrence_score * 0.25,
            3,
        )

        if confidence < LOOP_CONFIDENCE_THRESHOLD:
            return None

        signal_strength = "strong" if confidence >= 0.84 else "meaningful"
        description = pattern.heuristic_summary
        return LoopInsight(
            key=pattern.key,
            label=pattern.label,
            description=description,
            confidence=confidence,
            supporting_entry_ids=supporting_entry_ids,
            matched_stages=tuple(stage for stage, _ in stage_matches),
            evidence_count=total_hits,
            signal_strength=signal_strength,
            metadata={
                "total_hits": total_hits,
                "coverage_score": coverage_score,
                "distinct_entry_score": distinct_entry_score,
                "recurrence_score": recurrence_score,
            },
        )

    async def _persist_loop_tags(
        self,
        entries: Iterable[JournalEntry],
        loops: tuple[LoopInsight, ...],
    ) -> None:
        loop_map = {loop.key: loop for loop in loops}
        tagged_entry_ids = {
            entry_id
            for loop in loops
            for entry_id in loop.supporting_entry_ids
        }
        for entry in entries:
            if entry.entry_id not in tagged_entry_ids:
                continue
            matched_keys = sorted(
                loop_key
                for loop_key, loop in loop_map.items()
                if entry.entry_id in loop.supporting_entry_ids
            )
            merged_tags = sorted(set(entry.loop_tags) | set(matched_keys))
            metadata = dict(entry.score_metadata)
            metadata["loop_detection"] = {
                "patterns": matched_keys,
                "updated_at": datetime.now(UTC).isoformat(),
            }
            updated = JournalEntry(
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
                mirror_control=entry.mirror_control,
                mirror_distortion=entry.mirror_distortion,
                mirror_avoidance=entry.mirror_avoidance,
                mirror_future_self=entry.mirror_future_self,
                relevant_memory_note=entry.relevant_memory_note,
                compressed_truth=entry.compressed_truth,
                saveable_entry=entry.saveable_entry,
                mirror_text=entry.mirror_text,
                mirror_generated_at=entry.mirror_generated_at,
                extracted_themes=entry.extracted_themes,
                mentioned_entities=entry.mentioned_entities,
                loop_tags=merged_tags,
                confidence_score=max(entry.confidence_score or 0.0, max(loop.confidence for loop in loops)),
                score_metadata=metadata,
                created_at=entry.created_at,
                updated_at=datetime.now(UTC),
            )
            self.repository.store_loop_annotations(updated)

    async def _synthesize_loop_descriptions(
        self,
        loops: tuple[LoopInsight, ...],
        evidence: list[EntryLoopEvidence],
    ) -> tuple[LoopInsight, ...]:
        synthesized: list[LoopInsight] = []
        for loop in loops:
            prompt = self._build_synthesis_prompt(loop, evidence)
            response = await self.adapter.generate(
                LLMRequest(
                    system_prompt=(
                        "You are Denkraum. Rewrite the detected loop in calm, exact language. "
                        "Do not diagnose, moralize, or use therapy language. Return one short paragraph."
                    ),
                    conversation_messages=[ChatMessage(role=MessageRole.USER, content=prompt)],
                    temperature=0.2,
                    max_tokens=140,
                    response_format_hint=ResponseFormatHint.TEXT,
                )
            )
            description = _clean_llm_text(response.text)
            if not description or response.error:
                synthesized.append(loop)
                continue
            synthesized.append(
                LoopInsight(
                    key=loop.key,
                    label=loop.label,
                    description=description,
                    confidence=loop.confidence,
                    supporting_entry_ids=loop.supporting_entry_ids,
                    matched_stages=loop.matched_stages,
                    evidence_count=loop.evidence_count,
                    signal_strength=loop.signal_strength,
                    metadata=loop.metadata,
                )
            )
        return tuple(synthesized)

    def _build_synthesis_prompt(
        self,
        loop: LoopInsight,
        evidence: list[EntryLoopEvidence],
    ) -> str:
        supporting = [
            item
            for item in evidence
            if item.entry_id in set(loop.supporting_entry_ids)
        ]
        excerpts = "\n".join(
            f"- entry {item.entry_id}: {item.excerpt}"
            for item in supporting[:4]
        )
        return (
            f"Loop label: {loop.label}\n"
            f"Matched stages: {', '.join(loop.matched_stages)}\n"
            f"Confidence: {loop.confidence}\n"
            "Supporting excerpts:\n"
            f"{excerpts}"
        )


def build_entry_evidence(entries: Iterable[JournalEntry]) -> list[EntryLoopEvidence]:
    """Convert stored entries into loop-relevant evidence records."""

    evidence: list[EntryLoopEvidence] = []
    for entry in entries:
        if entry.entry_id is None:
            continue
        combined_text = "\n".join(
            part for part in (entry.summary, entry.hidden_thesis, entry.insight_text, entry.body) if part
        )
        stage_tags = extract_stage_tags(combined_text)
        if not stage_tags and not entry.loop_tags:
            continue
        evidence.append(
            EntryLoopEvidence(
                entry_id=entry.entry_id,
                created_at=entry.created_at,
                excerpt=(entry.summary or entry.body).strip()[:180],
                stage_tags=frozenset(stage_tags | set(entry.loop_tags)),
                existing_loop_tags=tuple(entry.loop_tags),
            )
        )
    return evidence


def _clean_llm_text(text: str) -> str | None:
    cleaned = " ".join(text.strip().split())
    if not cleaned or cleaned.startswith("Mock reflection placeholder."):
        return None
    return cleaned
