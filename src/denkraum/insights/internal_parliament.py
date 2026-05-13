"""Internal Parliament mode for surfacing active inner voices."""

from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Sequence

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from denkraum.conversation.models import ConversationSession, ReflectionDraft
from denkraum.insights.signal import has_enough_reflective_signal
from denkraum.language import SupportedLanguage
from denkraum.llm.base import BaseLLMAdapter, ChatMessage, LLMRequest, MessageRole, ResponseFormatHint
from denkraum.memory.models import JournalEntry
from denkraum.memory.repository import MemoryRepository

MIN_PARLIAMENT_MESSAGES = 3
MAX_VOICES = 4


@dataclass(frozen=True, slots=True)
class InternalVoice:
    """One plausible inner voice active in the current material."""

    label: str
    wants: str
    fears: str
    decision: str


@dataclass(frozen=True, slots=True)
class InternalParliamentResult:
    """Rendered parliament output plus structured voices."""

    voices: tuple[InternalVoice, ...]
    deciding_question: str
    source: str
    recovered: bool = False
    error: str | None = None

    def render_text(self, *, language: SupportedLanguage = SupportedLanguage.EN) -> str:
        """Render the parliament as a compact Telegram-ready block."""

        if not self.voices:
            return (
                "Internes Parlament\nDas Material ist noch zu dunn, um daraus klar getrennte Stimmen zu bilden."
                if language is SupportedLanguage.DE
                else "Internal Parliament\nThe material is still too thin to separate into distinct voices."
            )

        if language is SupportedLanguage.DE:
            lines = ["Internes Parlament", ""]
        else:
            lines = ["Internal Parliament", ""]
        for voice in self.voices:
            lines.extend(
                [
                    voice.label,
                    (
                        f"Will: {voice.wants}"
                        if language is SupportedLanguage.DE
                        else f"Wants: {voice.wants}"
                    ),
                    (
                        f"Furchtet: {voice.fears}"
                        if language is SupportedLanguage.DE
                        else f"Fears: {voice.fears}"
                    ),
                    (
                        f"Wurde drangen auf: {voice.decision}"
                        if language is SupportedLanguage.DE
                        else f"Would push for: {voice.decision}"
                    ),
                    "",
                ]
            )
        lines.extend(
            [
                "Welche Stimme sollte morgen entscheiden?"
                if language is SupportedLanguage.DE
                else "Which voice should decide tomorrow?",
                self.deciding_question,
            ]
        )
        return "\n".join(lines).strip()


class StructuredParliamentVoice(BaseModel):
    """Structured model contract for one internal voice."""

    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    label: str
    wants: str
    fears: str
    decision: str

    @field_validator("*", mode="before")
    @classmethod
    def coerce_text(cls, value: object) -> str:
        if value is None:
            return ""
        if isinstance(value, str):
            return value
        return str(value)


class StructuredParliament(BaseModel):
    """Structured contract for Internal Parliament generation."""

    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    voices: list[StructuredParliamentVoice] = Field(default_factory=list)
    deciding_question: str | None = None


def can_generate_parliament_from_session(session: ConversationSession | None) -> bool:
    """Return whether the current session has enough material for parliament mode."""

    if session is None:
        return False
    if session.message_count < MIN_PARLIAMENT_MESSAGES:
        return False
    text = "\n".join(message.text for message in session.raw_user_messages)
    return has_enough_reflective_signal(text, min_words=22)


def fallback_internal_parliament(text: str) -> InternalParliamentResult:
    """Infer a small parliament heuristically when structured output is unavailable."""

    lowered = text.lower()
    candidates: list[tuple[int, InternalVoice]] = []

    def add(score: int, label: str, wants: str, fears: str, decision: str) -> None:
        candidates.append((score, InternalVoice(label=label, wants=wants, fears=fears, decision=decision)))

    if any(token in lowered for token in ("should", "must", "discipl", "control", "composure")):
        add(
            5,
            "The stoic",
            "composure, proportion, and a narrower view of what is actually controllable",
            "being ruled by panic or reaction",
            "strip the problem to one controllable next step",
        )
    if any(token in lowered for token in ("tired", "exhaust", "drained", "overwhelmed", "scattered")):
        add(
            6,
            "The exhausted one",
            "relief, quiet, and fewer demands",
            "another round of pressure it cannot absorb",
            "reduce obligations before attempting a heroic solution",
        )
    if any(token in lowered for token in ("should", "failure", "lazy", "weak", "not enough", "my fault")):
        add(
            7,
            "The judge",
            "correction, standards, and a cleaner account of failure",
            "leniency becoming decay",
            "push for a harder, less forgiving decision",
        )
    if any(token in lowered for token in ("loyal", "family", "belong", "disappoint", "owe", "relationship")):
        add(
            7,
            "The loyalist",
            "continuity, loyalty, and protection of important bonds",
            "becoming the one who betrays or disappoints",
            "preserve the relationship even if the self has to narrow",
        )
    if any(token in lowered for token in ("hope", "longing", "love", "romantic", "possibility", "maybe this time")):
        add(
            5,
            "The romantic",
            "meaning, possibility, and a more beautiful reading of events",
            "settling for a life that feels emotionally dead",
            "wait for the version of the choice that still preserves hope",
        )
    if any(token in lowered for token in ("avoid", "delay", "later", "postpone", "hesitat", "not yet")):
        add(
            8,
            "The avoidant one",
            "temporary relief and one more day without consequence",
            "the irreversible cost of a clear move",
            "delay the decision until the emotional weather changes",
        )
    if any(token in lowered for token in ("ambition", "achieve", "build", "advance", "career", "progress")):
        add(
            4,
            "The ambitious one",
            "movement, growth, and evidence that the self is not stagnating",
            "wasting time in loops that produce no change",
            "choose the path that compounds future advantage",
        )

    if not candidates:
        candidates = [
            (
                5,
                InternalVoice(
                    label="The cautious one",
                    wants="safety and a slower pace",
                    fears="a decision whose cost cannot be taken back",
                    decision="wait until the picture feels more certain",
                ),
            ),
            (
                5,
                InternalVoice(
                    label="The honest one",
                    wants="a cleaner account of what is already known",
                    fears="drifting in self-protective ambiguity",
                    decision="name the conflict directly and act from there",
                ),
            ),
        ]

    voices = tuple(voice for _, voice in sorted(candidates, key=lambda item: item[0], reverse=True)[:MAX_VOICES])
    return InternalParliamentResult(
        voices=voices,
        deciding_question="Which of these voices can carry consequence without distorting the situation?",
        source="heuristic",
        recovered=True,
        error="fallback",
    )


class InternalParliamentService:
    """Generate and optionally persist Internal Parliament output."""

    def __init__(
        self,
        *,
        adapter: BaseLLMAdapter,
        repository: MemoryRepository | None = None,
    ) -> None:
        self.adapter = adapter
        self.repository = repository

    async def generate_for_session(self, session: ConversationSession) -> InternalParliamentResult:
        """Generate parliament output for the current session."""

        if not can_generate_parliament_from_session(session):
            return InternalParliamentResult(
                voices=(),
                deciding_question="Which voice should decide tomorrow?",
                source="session",
                error="insufficient_material",
            )

        text = "\n".join(message.text for message in session.raw_user_messages)
        result = await self._generate(text=text, source="session")
        self._persist_session_metadata(session, result)
        return result

    async def generate_for_entry(self, entry: JournalEntry) -> InternalParliamentResult:
        """Generate parliament output for a saved entry."""

        text = "\n".join(part for part in (entry.summary, entry.hidden_thesis, entry.body) if part)
        return await self._generate(text=text, source="entry")

    async def _generate(self, *, text: str, source: str) -> InternalParliamentResult:
        request = LLMRequest(
            system_prompt=(
                "You are Denkraum. Identify 2 to 4 plausible inner voices active in the writing. "
                "Be serious, precise, and restrained. No diagnosis. No cartoon roleplay. "
                "Return JSON only with fields: voices[{label,wants,fears,decision}], deciding_question."
            ),
            conversation_messages=[
                ChatMessage(
                    role=MessageRole.USER,
                    content=(
                        "Material:\n"
                        f"{text}\n\n"
                        "Identify the few active voices, what each wants, what each fears, and what decision each would push for."
                    ),
                )
            ],
            temperature=0.3,
            max_tokens=500,
            response_format_hint=ResponseFormatHint.JSON,
        )
        response = await self.adapter.generate(request)
        if response.error:
            fallback = fallback_internal_parliament(text)
            return InternalParliamentResult(
                voices=fallback.voices,
                deciding_question=fallback.deciding_question,
                source=source,
                recovered=True,
                error=response.error,
            )

        parsed = _parse_parliament(response.text)
        if parsed is None:
            fallback = fallback_internal_parliament(text)
            return InternalParliamentResult(
                voices=fallback.voices,
                deciding_question=fallback.deciding_question,
                source=source,
                recovered=True,
                error="malformed_json",
            )
        return InternalParliamentResult(
            voices=tuple(
                InternalVoice(
                    label=voice.label,
                    wants=voice.wants,
                    fears=voice.fears,
                    decision=voice.decision,
                )
                for voice in parsed.voices[:MAX_VOICES]
            ),
            deciding_question=parsed.deciding_question
            or "Which voice should decide tomorrow?",
            source=source,
            recovered=False,
        )

    def _persist_session_metadata(
        self,
        session: ConversationSession,
        result: InternalParliamentResult,
    ) -> None:
        if self.repository is None:
            return
        draft = session.reflection_draft or ReflectionDraft()
        metadata = dict(draft.score_metadata)
        metadata["internal_parliament"] = {
            "voices": [
                {
                    "label": voice.label,
                    "wants": voice.wants,
                    "fears": voice.fears,
                    "decision": voice.decision,
                }
                for voice in result.voices
            ],
            "deciding_question": result.deciding_question,
            "recovered": result.recovered,
        }
        draft.score_metadata = metadata
        session.reflection_draft = draft
        self.repository.update_session(session)


def _parse_parliament(raw_text: str) -> StructuredParliament | None:
    cleaned = raw_text.strip()
    if not cleaned:
        return None
    json_candidate = _extract_json_object(cleaned)
    if json_candidate is None:
        return None
    try:
        parsed = StructuredParliament.model_validate_json(json_candidate)
    except ValidationError:
        return None
    if len(parsed.voices) < 2:
        return None
    return parsed


def _extract_json_object(text: str) -> str | None:
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    for index in range(start, len(text)):
        char = text[index]
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start : index + 1]
    return None
