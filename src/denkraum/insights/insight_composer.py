"""Structured insight contract and parsing helpers for model output."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
import json
from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError, field_validator

from denkraum.conversation.models import ReflectionDraft
from denkraum.language import SupportedLanguage
from denkraum.llm.base import LLMResponse


class StructuredInsight(BaseModel):
    """Contract the model should satisfy for reflective output."""

    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    hidden_thesis: str | None = None
    clarifying_question_1: str | None = None
    clarifying_question_2: str | None = None
    mirror_control: str | None = None
    mirror_distortion: str | None = None
    mirror_avoidance: str | None = None
    mirror_future_self: str | None = None
    relevant_memory_note: str | None = None
    recurring_tensions: str | None = None
    unfinished_questions: str | None = None
    repeated_emotional_signatures: str | None = None
    unwritten_sentence: str | None = None
    weekly_meta_insight: str | None = None
    final_insight: str | None = None
    compressed_truth: str | None = None
    saveable_entry: str | None = None

    @field_validator("*", mode="before")
    @classmethod
    def coerce_textual_fields(cls, value: Any) -> Any:
        """Coerce common malformed shapes into text instead of failing loudly."""

        if value is None:
            return None
        if isinstance(value, str):
            return value
        if isinstance(value, list):
            return "\n".join(str(item).strip() for item in value if str(item).strip())
        if isinstance(value, dict):
            return json.dumps(value, ensure_ascii=True, sort_keys=True)
        return str(value)

    def to_reflection_draft(self) -> ReflectionDraft:
        """Map structured insight output into the session draft shape."""

        return ReflectionDraft(
            summary=self.weekly_meta_insight or self.final_insight,
            hidden_thesis=self.hidden_thesis,
            insight_text=self.saveable_entry or self.weekly_meta_insight or self.final_insight,
            clarifying_question_1=self.clarifying_question_1,
            clarifying_question_2=self.clarifying_question_2,
            mirror_control=self.mirror_control,
            mirror_distortion=self.mirror_distortion,
            mirror_avoidance=self.mirror_avoidance,
            mirror_future_self=self.mirror_future_self,
            relevant_memory_note=self.relevant_memory_note,
            compressed_truth=self.compressed_truth,
            saveable_entry=self.saveable_entry,
            mirror_generated_at=datetime.now(UTC)
            if any(
                [
                    self.mirror_control,
                    self.mirror_distortion,
                    self.mirror_avoidance,
                    self.mirror_future_self,
                ]
            )
            else None,
        )


@dataclass(frozen=True, slots=True)
class InsightParseResult:
    """Result of parsing or recovering a model response."""

    insight: StructuredInsight
    recovered: bool
    error: str | None = None


def output_contract() -> dict[str, str]:
    """Return a human-editable description of the output contract."""

    return {
        "hidden_thesis": "The unstated claim, commitment, or demand beneath the user's material.",
        "clarifying_question_1": "First sharp follow-up question if more clarity is needed.",
        "clarifying_question_2": "Second follow-up question if one more angle would help.",
        "mirror_control": "What the user is trying to control too tightly.",
        "mirror_distortion": "Where the user may be mis-seeing or over-shaping reality.",
        "mirror_avoidance": "What the user may be avoiding naming or facing.",
        "mirror_future_self": "What the wiser future self would likely say now.",
        "relevant_memory_note": "One short note connecting the current material to useful prior memory, if any.",
        "recurring_tensions": "A compact note on tensions or conflicts that keep returning across entries.",
        "unfinished_questions": "A concise description of what remains unresolved.",
        "repeated_emotional_signatures": "Repeated emotional or tonal signatures visible across entries.",
        "unwritten_sentence": "One sentence the user probably would not have written themselves but that fits the material.",
        "weekly_meta_insight": "A compact weekly-level synthesis across repeated patterns, tensions, and drift.",
        "final_insight": "The most useful reflective insight in calm exact language.",
        "compressed_truth": "One compressed sentence with the hard core truth.",
        "saveable_entry": "A clean paragraph that can be saved as the reflective entry.",
    }


def output_contract_description() -> str:
    """Render the output contract as editable prose for prompts."""

    return "\n".join(f"- {key}: {description}" for key, description in output_contract().items())


def output_contract_example() -> str:
    """Return a minimal JSON example matching the contract."""

    example = StructuredInsight(
        hidden_thesis="I want the comfort of certainty without the cost of choosing.",
        clarifying_question_1="What decision are you postponing by staying abstract?",
        clarifying_question_2="What cost of honesty are you trying not to pay?",
        mirror_control="You are trying to control the emotional reaction before speaking plainly.",
        mirror_distortion="You may be treating discomfort as proof that speaking would be wrong.",
        mirror_avoidance="You are avoiding the social cost of a clean boundary.",
        mirror_future_self="Your future self would likely prefer one honest rupture over a long falseness.",
        relevant_memory_note="This resembles the earlier pattern of over-agreeing and later resentment.",
        recurring_tensions="You keep wanting relief from tension without accepting the consequence that would end it.",
        unfinished_questions="What cost of honesty still feels too high to pay?",
        repeated_emotional_signatures="Delay, tightening pressure, and reluctant clarity keep recurring.",
        unwritten_sentence="You are not short on clarity; you are short on permission to act on it.",
        weekly_meta_insight="The week did not lack insight; it lacked a tolerated consequence.",
        final_insight="The real issue is not uncertainty but reluctance to absorb the consequence of a clear choice.",
        compressed_truth="You already know enough; what you resist is the price of acting on it.",
        saveable_entry="I keep naming this as confusion, but the deeper truth is that I dislike the consequence of a clear choice more than I lack clarity itself.",
    )
    return example.model_dump_json(indent=2)


def parse_model_output(raw_text: str) -> InsightParseResult:
    """Parse structured model output and recover gracefully from malformed responses."""

    cleaned = raw_text.strip()
    if not cleaned:
        fallback = _recover_from_text("No usable model output was returned.")
        return InsightParseResult(insight=fallback, recovered=True, error="empty_response")

    json_candidate = _extract_json_object(cleaned)
    if json_candidate is not None:
        try:
            return InsightParseResult(
                insight=StructuredInsight.model_validate_json(json_candidate),
                recovered=False,
                error=None,
            )
        except ValidationError as exc:
            recovered = _recover_from_text(cleaned)
            return InsightParseResult(insight=recovered, recovered=True, error=str(exc))

    recovered = _recover_from_text(cleaned)
    return InsightParseResult(insight=recovered, recovered=True, error="malformed_json")


def compose_insight(raw_text: str) -> InsightParseResult:
    """Parse model output into the structured contract."""

    return parse_model_output(raw_text)


def compose_insight_from_response(response: LLMResponse) -> InsightParseResult:
    """Parse a normalized LLM response without leaking raw broken JSON."""

    if response.error:
        fallback = _recover_from_text(
            f"The reflective model failed: {response.error}"
        )
        return InsightParseResult(insight=fallback, recovered=True, error=response.error)
    return parse_model_output(response.text)


def safe_render_user_text(result: InsightParseResult) -> str:
    """Render only useful text for the user, never raw broken JSON."""

    insight = result.insight
    parts = [
        insight.weekly_meta_insight,
        insight.final_insight,
        insight.compressed_truth,
        insight.clarifying_question_1,
    ]
    cleaned = [part.strip() for part in parts if part and part.strip()]
    return "\n\n".join(cleaned)


def safe_render_weekly_text(
    result: InsightParseResult,
    *,
    language: SupportedLanguage = SupportedLanguage.EN,
) -> str:
    """Render a compact weekly report from structured insight output."""

    insight = result.insight
    sections: list[str] = []
    if insight.weekly_meta_insight:
        sections.extend([
            "Wochenblick" if language is SupportedLanguage.DE else "Weekly view",
            insight.weekly_meta_insight,
        ])
    if insight.recurring_tensions:
        sections.extend([
            "",
            "Wiederkehrende Spannungen" if language is SupportedLanguage.DE else "Recurring tensions",
            insight.recurring_tensions,
        ])
    if insight.unfinished_questions:
        sections.extend([
            "",
            "Offene Fragen" if language is SupportedLanguage.DE else "Unfinished questions",
            insight.unfinished_questions,
        ])
    if insight.repeated_emotional_signatures:
        sections.extend([
            "",
            "Wiederholte Signaturen" if language is SupportedLanguage.DE else "Repeated signatures",
            insight.repeated_emotional_signatures,
        ])
    if insight.unwritten_sentence:
        sections.extend([
            "",
            "Ein Satz, den du selbst so wohl nicht geschrieben hattest"
            if language is SupportedLanguage.DE
            else "One unwritten sentence",
            insight.unwritten_sentence,
        ])
    if insight.relevant_memory_note:
        sections.extend([
            "",
            "Relevante Erinnerung" if language is SupportedLanguage.DE else "Relevant memory",
            insight.relevant_memory_note,
        ])
    if not sections:
        return safe_render_user_text(result)
    return "\n".join(sections).strip()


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


def _recover_from_text(text: str) -> StructuredInsight:
    cleaned = _clean_recovery_text(text)
    if not cleaned:
        cleaned = "No usable reflective output was produced."
    compressed = cleaned
    if len(compressed) > 160:
        compressed = compressed[:157].rstrip() + "..."
    return StructuredInsight(
        final_insight=cleaned,
        compressed_truth=compressed,
        saveable_entry=cleaned,
    )


def _clean_recovery_text(text: str) -> str:
    """Remove obvious JSON/container noise from malformed model output."""

    cleaned = text.replace("```json", " ").replace("```", " ")
    for token in ("{", "}", "[", "]", '"'):
        cleaned = cleaned.replace(token, " ")
    return " ".join(cleaned.replace("\n", " ").split()).strip()
