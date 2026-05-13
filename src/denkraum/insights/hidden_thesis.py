"""Hidden thesis detection for current-session reflective material."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from denkraum.conversation.models import ConversationSession, ReflectionDraft
from denkraum.conversation.modes import ConversationMode
from denkraum.conversation.prompts import build_llm_request_for_session
from denkraum.insights.insight_composer import compose_insight_from_response
from denkraum.insights.signal import has_enough_reflective_signal
from denkraum.language import SupportedLanguage
from denkraum.llm.base import BaseLLMAdapter
from denkraum.memory.models import JournalEntry
from denkraum.memory.repository import MemoryRepository

MIN_MESSAGES_FOR_HIDDEN_THESIS = 3
MIN_CONFIDENCE_TO_SURFACE = 0.66

_CUE_SETS: dict[str, tuple[str, ...]] = {
    "avoidance": (
        "avoid",
        "avoiding",
        "delay",
        "delaying",
        "postpone",
        "postponing",
        "stall",
        "hesitat",
        "later",
        "not yet",
        "circling",
        "procrastinat",
    ),
    "ambiguity": (
        "uncertain",
        "uncertainty",
        "unclear",
        "confused",
        "confusion",
        "not sure",
        "maybe",
        "mixed",
        "ambivalent",
    ),
    "approval": (
        "approval",
        "accepted",
        "belong",
        "belonging",
        "disappoint",
        "reaction",
        "upset",
        "conflict",
        "keep the peace",
        "liked",
    ),
    "maintenance": (
        "maintain",
        "maintenance",
        "structure",
        "routine",
        "role",
        "keep going",
        "hold together",
        "functioning",
        "stable",
        "dut",
        "should",
        "must",
        "supposed",
    ),
    "alienation": (
        "alienated",
        "estranged",
        "distant",
        "detached",
        "numb",
        "empty",
        "not mine",
        "wrong life",
        "wrong shape",
        "misaligned",
    ),
    "pressure": (
        "stress",
        "pressure",
        "overwhelmed",
        "exhausted",
        "tired",
        "drained",
        "low focus",
        "scattered",
        "burnt out",
    ),
    "boundary": (
        "say yes",
        "resent",
        "resentment",
        "guilt",
        "boundary",
        "honesty",
        "disappointing someone",
        "people pleasing",
    ),
}


@dataclass(frozen=True, slots=True)
class HiddenThesisHeuristic:
    """Heuristic candidate inferred from current writing."""

    key: str
    thesis: str
    confidence: float
    evidence: tuple[str, ...] = ()
    cue_counts: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class HiddenThesisResult:
    """Normalized output of the hidden thesis engine."""

    thesis: str | None
    confidence: float
    should_surface: bool
    source: str
    evidence: tuple[str, ...] = ()
    metadata: dict[str, object] = field(default_factory=dict)
    recovered: bool = False
    error: str | None = None

    def render_text(self, *, language: SupportedLanguage = SupportedLanguage.EN) -> str:
        """Return a Telegram-friendly hidden thesis block."""

        if not self.thesis:
            return (
                "Verborgene These\nNoch ist keine stabile verborgene These sichtbar."
                if language is SupportedLanguage.DE
                else "Hidden thesis\nNo stable hidden thesis is visible yet."
            )
        return (
            f"Verborgene These\n{self.thesis}"
            if language is SupportedLanguage.DE
            else f"Hidden thesis\n{self.thesis}"
        )


def should_attempt_hidden_thesis(session: ConversationSession | None) -> bool:
    """Return whether a session has enough material for hidden-thesis inference."""

    if session is None:
        return False
    if session.mode is not ConversationMode.DEEP or session.message_count < MIN_MESSAGES_FOR_HIDDEN_THESIS:
        return False
    text = "\n".join(message.text for message in session.raw_user_messages)
    return has_enough_reflective_signal(text, min_words=18)


def infer_hidden_thesis(text: str) -> str | None:
    """Return a heuristic hidden thesis from freeform text."""

    return infer_hidden_thesis_heuristic(text).thesis


def infer_hidden_thesis_heuristic(text: str) -> HiddenThesisHeuristic:
    """Infer a likely unspoken claim from text without using an LLM."""

    stripped = text.strip()
    if not stripped:
        return HiddenThesisHeuristic(
            key="empty",
            thesis="",
            confidence=0.0,
        )

    cue_counts = {key: _count_markers(stripped, markers) for key, markers in _CUE_SETS.items()}
    candidates = [
        _candidate_uncertainty_as_avoidance(cue_counts),
        _candidate_approval_over_truth(cue_counts),
        _candidate_maintained_misalignment(cue_counts),
        _candidate_delay_as_shelter(cue_counts),
        _candidate_boundary_for_harmony(cue_counts),
    ]
    best = max(candidates, key=lambda candidate: candidate.confidence)
    if best.confidence < 0.34:
        return HiddenThesisHeuristic(
            key="weak",
            thesis="There is pressure here, but the unstated claim is not stable enough to name yet.",
            confidence=0.32,
            evidence=("The material is still too thin or too diffuse.",),
            cue_counts=cue_counts,
        )
    return best


class HiddenThesisService:
    """Blend heuristics and LLM synthesis into one session-facing result."""

    def __init__(
        self,
        *,
        adapter: BaseLLMAdapter,
        repository: MemoryRepository | None = None,
    ) -> None:
        self.adapter = adapter
        self.repository = repository

    async def detect_for_session(self, session: ConversationSession) -> HiddenThesisResult:
        """Detect and persist a hidden thesis for current-session material."""

        if not should_attempt_hidden_thesis(session):
            return HiddenThesisResult(
                thesis=None,
                confidence=0.0,
                should_surface=False,
                source="insufficient_material",
                evidence=("Deep mode needs at least three substantial user messages.",),
                metadata={"message_count": session.message_count},
                error="insufficient_material",
            )

        text = "\n".join(message.text for message in session.raw_user_messages)
        heuristic = infer_hidden_thesis_heuristic(text)
        memories = self._relevant_memories_for_session(session)
        request = build_llm_request_for_session(session=session, relevant_memories=memories)
        response = await self.adapter.generate(request)
        parsed = compose_insight_from_response(response)
        llm_thesis = _clean_candidate(parsed.insight.hidden_thesis)

        thesis = heuristic.thesis
        confidence = heuristic.confidence
        source = "heuristic"
        recovered = parsed.recovered
        error = parsed.error

        if llm_thesis and not parsed.recovered:
            thesis = llm_thesis
            confidence = max(confidence, 0.74)
            source = "llm+heuristic"
        elif llm_thesis:
            confidence = max(confidence, 0.62)
            source = "llm_recovered+heuristic"

        if not thesis:
            return HiddenThesisResult(
                thesis=None,
                confidence=confidence,
                should_surface=False,
                source=source,
                evidence=heuristic.evidence,
                metadata={"cue_counts": heuristic.cue_counts},
                recovered=recovered,
                error=error,
            )

        should_surface = confidence >= MIN_CONFIDENCE_TO_SURFACE
        result = HiddenThesisResult(
            thesis=thesis,
            confidence=confidence,
            should_surface=should_surface,
            source=source,
            evidence=heuristic.evidence,
            metadata={
                "cue_counts": heuristic.cue_counts,
                "heuristic_key": heuristic.key,
                "memory_count": len(memories),
            },
            recovered=recovered,
            error=error,
        )
        self._apply_to_session(session, result)
        return result

    def _apply_to_session(self, session: ConversationSession, result: HiddenThesisResult) -> None:
        draft = session.reflection_draft or ReflectionDraft()
        draft.hidden_thesis = result.thesis
        draft.confidence_score = max(draft.confidence_score or 0.0, result.confidence)
        merged_metadata = dict(draft.score_metadata)
        merged_metadata["hidden_thesis"] = {
            "source": result.source,
            "confidence": round(result.confidence, 3),
            "evidence": list(result.evidence),
            "cue_counts": result.metadata.get("cue_counts", {}),
        }
        draft.score_metadata = merged_metadata
        draft.updated_at = session.updated_at
        session.reflection_draft = draft
        if self.repository is not None:
            self.repository.update_session(session)

    def _relevant_memories_for_session(self, session: ConversationSession) -> Sequence[JournalEntry]:
        if self.repository is None or not session.raw_user_messages:
            return ()
        topic = session.reflection_draft.summary if session.reflection_draft else None
        if not topic:
            topic = session.raw_user_messages[-1].text
        return self.repository.fetch_recent_entries_relevant_to_topic(
            user_id=session.user_id,
            topic=topic,
            limit=3,
        )


def _count_markers(text: str, markers: tuple[str, ...]) -> int:
    lowered = text.lower()
    return sum(lowered.count(marker) for marker in markers)


def _candidate_uncertainty_as_avoidance(cue_counts: dict[str, int]) -> HiddenThesisHeuristic:
    confidence = min(0.9, 0.22 + cue_counts["ambiguity"] * 0.11 + cue_counts["avoidance"] * 0.15)
    return HiddenThesisHeuristic(
        key="uncertainty_as_avoidance",
        thesis=(
            "I keep calling this uncertainty, but the deeper issue is reluctance to absorb "
            "the consequence of a clear choice."
        ),
        confidence=confidence,
        evidence=(
            "Ambiguity language keeps appearing beside delay or avoidance language.",
        ),
        cue_counts=cue_counts,
    )


def _candidate_approval_over_truth(cue_counts: dict[str, int]) -> HiddenThesisHeuristic:
    confidence = min(0.88, 0.18 + cue_counts["approval"] * 0.17 + cue_counts["avoidance"] * 0.1)
    return HiddenThesisHeuristic(
        key="approval_over_truth",
        thesis="I am protecting belonging or approval more than the truth I already sense.",
        confidence=confidence,
        evidence=("Approval, conflict, or social-reaction cues dominate the material.",),
        cue_counts=cue_counts,
    )


def _candidate_maintained_misalignment(cue_counts: dict[str, int]) -> HiddenThesisHeuristic:
    confidence = min(
        0.91,
        0.2 + cue_counts["maintenance"] * 0.12 + cue_counts["pressure"] * 0.1 + cue_counts["alienation"] * 0.18,
    )
    return HiddenThesisHeuristic(
        key="maintained_misalignment",
        thesis="I feel increasingly misaligned with the life structure I am still trying to maintain.",
        confidence=confidence,
        evidence=("Maintenance language appears together with fatigue, pressure, or alienation cues.",),
        cue_counts=cue_counts,
    )


def _candidate_delay_as_shelter(cue_counts: dict[str, int]) -> HiddenThesisHeuristic:
    confidence = min(0.86, 0.2 + cue_counts["avoidance"] * 0.16 + cue_counts["pressure"] * 0.12)
    return HiddenThesisHeuristic(
        key="delay_as_shelter",
        thesis="Delay is functioning as temporary emotional shelter, even though it is making the pressure worse.",
        confidence=confidence,
        evidence=("Avoidance and pressure cues appear together often enough to suggest a loop.",),
        cue_counts=cue_counts,
    )


def _candidate_boundary_for_harmony(cue_counts: dict[str, int]) -> HiddenThesisHeuristic:
    confidence = min(0.89, 0.17 + cue_counts["boundary"] * 0.18 + cue_counts["approval"] * 0.11)
    return HiddenThesisHeuristic(
        key="boundary_for_harmony",
        thesis="I am preserving outer harmony by repeatedly moving against my own boundary.",
        confidence=confidence,
        evidence=("Boundary, resentment, guilt, or social-preservation cues are clustered.",),
        cue_counts=cue_counts,
    )


def _clean_candidate(text: str | None) -> str | None:
    if text is None:
        return None
    cleaned = " ".join(text.strip().split())
    return cleaned or None
