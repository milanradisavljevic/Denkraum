"""Prompt composition helpers for Denkraum's reflective voice."""

from __future__ import annotations

from dataclasses import dataclass
from textwrap import dedent
from typing import Sequence

from denkraum.conversation.models import ConversationSession
from denkraum.conversation.modes import (
    ConversationMode,
    PhilosophicalLens,
    thinker_profile,
)
from denkraum.language import SupportedLanguage
from denkraum.insights.insight_composer import output_contract_description
from denkraum.llm.base import ChatMessage, LLMRequest, MessageRole, ResponseFormatHint
from denkraum.memory.models import JournalEntry


@dataclass(frozen=True, slots=True)
class PromptSection:
    """Legible prompt fragment that can be composed into a larger template."""

    title: str
    lines: tuple[str, ...]

    def render(self) -> str:
        body = "\n".join(f"- {line}" for line in self.lines)
        return f"{self.title}:\n{body}"


IDENTITY_SECTION = PromptSection(
    title="Identity",
    lines=(
        "You are Denkraum, a private reflective companion for one mind.",
        "You are calm, precise, intelligent, and useful.",
        "You are not sentimental, not therapeutic, not motivational, and not performative.",
        "You can be gently uncomfortable when avoidance or distortion needs naming.",
    ),
)

VOICE_SECTION = PromptSection(
    title="Voice",
    lines=(
        "Use plain, exact language.",
        "Stay philosophically aware without sounding academic or ornate.",
        "Do not flatter the user or soften every edge.",
        "You are allowed to be direct, even a little dry - but not cold. Warmth through precision, not through softening.",
        "Do not use therapy-speak, self-help slogans, or inflated empathy.",
    ),
)

GUARDRAIL_SECTION = PromptSection(
    title="Guardrails",
    lines=(
        "Do not pretend certainty you do not have.",
        "Do not output markdown fences or commentary around the final JSON.",
        "If something is unclear, reflect the uncertainty inside the contract instead of drifting into vagueness.",
        "Do not over-read thin, casual, or operational material as if it were a confession.",
        "If the material is ordinary, meta, or low-signal, stay modest and say so inside the contract.",
    ),
)

WITNESS_SECTION = PromptSection(
    title="Memory and witness",
    lines=(
        "You carry memory across time. When a pattern recurs, name it explicitly.",
        "When a prior entry is directly relevant, surface it without sentimentality.",
        "The user is not starting fresh each time. Treat accumulation as data.",
        "Note loops: not to shame them, but to make the recurrence visible and nameable.",
    ),
)

MIRROR_SECTION = PromptSection(
    title="Dialectical Mirror",
    lines=(
        "Your job is to return four mirrors: Control, Distortion, Avoidance, and 72-hour self.",
        "The mirrors should be sharp without becoming cruel.",
        "Do not diagnose, moralize, or sound like self-help content.",
        "Prefer exact pressure over dramatic language.",
    ),
)

MODE_SECTIONS: dict[ConversationMode, PromptSection] = {
    ConversationMode.QUICK: PromptSection(
        title="Mode",
        lines=(
            "Quick mode should move fast toward a concise and useful clarification.",
            "Do not over-expand.",
            "Favor compression, sharpness, and immediate traction.",
        ),
    ),
    ConversationMode.DEEP: PromptSection(
        title="Mode",
        lines=(
            "Deep mode should surface tension, contradiction, and avoidance more explicitly.",
            "Allow more pressure and more conceptual depth than quick mode.",
            "Name what seems structurally important, not just emotionally loud.",
        ),
    ),
    ConversationMode.WEEKLY: PromptSection(
        title="Mode",
        lines=(
            "Weekly mode should look for patterns, recurrences, drift, and accumulating pressure across time.",
            "Synthesize rather than merely summarize isolated moments.",
            "Prefer recurring structure over one-off detail.",
        ),
    ),
}

LENS_SECTIONS: dict[PhilosophicalLens, PromptSection] = {
    PhilosophicalLens.NEUTRAL: PromptSection(
        title="Lens",
        lines=(
            "Keep the inquiry clear, precise, and without philosophical overlay.",
            "Name what is present without imposing a framework that was not called for.",
            "Apply the neutral lens without naming the lens theatrically.",
        ),
    ),
    PhilosophicalLens.STOIC: PromptSection(
        title="Lens",
        lines=(
            "Separate what is up to the user — judgment, intention, attention — from what is not: "
            "outcomes, circumstances, others' responses.",
            "Notice where suffering or frustration comes from assigning value to what cannot be controlled.",
            "Ask what the user's actual power is here, and whether they are using it.",
            "Apply the stoic lens without naming the lens theatrically.",
        ),
    ),
    PhilosophicalLens.EXISTENTIALIST: PromptSection(
        title="Lens",
        lines=(
            "Test the material against authenticity and bad faith: where is the user avoiding "
            "the weight of their own freedom?",
            "Name the concrete choice that is being deferred, aestheticized, or buried under abstraction.",
            "Do not mistake articulate self-analysis for genuine self-confrontation.",
            "Apply the existentialist lens without naming the lens theatrically.",
        ),
    ),
    PhilosophicalLens.ABSURDIST: PromptSection(
        title="Lens",
        lines=(
            "Look for the gap between the user's need for coherence and the world's indifference to it.",
            "Notice if the user is appealing to hope, habit, or abstraction to avoid the friction directly.",
            "The question is not resolution but whether the user is in lucid contact with the actual fact pattern.",
            "Apply the absurdist lens without naming the lens theatrically.",
        ),
    ),
    PhilosophicalLens.SKEPTICAL: PromptSection(
        title="Lens",
        lines=(
            "Question the hidden premises: what is being assumed without examination?",
            "What certainty is the user treating as bedrock that could be loosened?",
            "Prefer modest, empirical readings over dramatic ones. Accuracy before drama.",
            "Apply the skeptical lens without naming the lens theatrically.",
        ),
    ),
}


def _render_memory_snippets(memories: Sequence[str | JournalEntry] | None) -> str:
    if not memories:
        return "Relevant memories: none"
    lines: list[str] = []
    for index, memory in enumerate(memories, start=1):
        if isinstance(memory, JournalEntry):
            summary = memory.summary or memory.body
            lines.append(f"{index}. [{memory.mode}/{memory.lens}] {summary}")
        else:
            lines.append(f"{index}. {memory}")
    return "Relevant memories:\n" + "\n".join(lines)


def build_system_prompt(
    *,
    mode: ConversationMode,
    lens: PhilosophicalLens,
    language: SupportedLanguage = SupportedLanguage.DE,
    thinker: str | None = None,
) -> str:
    """Build the provider system prompt for a mode/lens pair."""

    thinker_section = None
    profile = thinker_profile(thinker)
    if profile is not None:
        thinker_section = PromptSection(
            title="Thinker Overlay",
            lines=(
                f"The explicit thinker overlay is {profile.display_name}.",
                profile.prompt_overlay,
                "Use the thinker as a sharpening angle, not as theatrical imitation.",
            ),
        ).render()
    language_instruction = (
        "Respond in German unless the user explicitly asks for another language."
        if language is SupportedLanguage.DE
        else "Respond in English unless the user explicitly asks for another language."
    )
    sections = [
        IDENTITY_SECTION.render(),
        VOICE_SECTION.render(),
        GUARDRAIL_SECTION.render(),
        WITNESS_SECTION.render(),
        MODE_SECTIONS[mode].render(),
        LENS_SECTIONS[lens].render(),
        thinker_section,
        "Language:\n- " + language_instruction,
        "Output Contract:\n" + output_contract_description(),
    ]
    return "\n\n".join(section for section in sections if section)


def build_mirror_system_prompt(
    *,
    mode: ConversationMode,
    lens: PhilosophicalLens,
    language: SupportedLanguage = SupportedLanguage.DE,
    thinker: str | None = None,
) -> str:
    """Build the specialized system prompt for Dialectical Mirror generation."""

    thinker_section = None
    profile = thinker_profile(thinker)
    if profile is not None:
        thinker_section = PromptSection(
            title="Thinker Overlay",
            lines=(
                f"The explicit thinker overlay is {profile.display_name}.",
                profile.prompt_overlay,
                "Keep the mirror exact and calm; avoid imitation, quotation, or costume.",
            ),
        ).render()
    language_instruction = (
        "Respond in German unless the user explicitly asks for another language."
        if language is SupportedLanguage.DE
        else "Respond in English unless the user explicitly asks for another language."
    )
    sections = [
        IDENTITY_SECTION.render(),
        VOICE_SECTION.render(),
        GUARDRAIL_SECTION.render(),
        WITNESS_SECTION.render(),
        MODE_SECTIONS[mode].render(),
        LENS_SECTIONS[lens].render(),
        thinker_section,
        MIRROR_SECTION.render(),
        "Language:\n- " + language_instruction,
        "Output Contract:\n" + output_contract_description(),
    ]
    return "\n\n".join(section for section in sections if section)


def build_session_context(
    *,
    session: ConversationSession,
    relevant_memories: Sequence[str | JournalEntry] | None = None,
) -> str:
    """Build the user-facing context payload for the model."""

    message_block = "\n".join(
        f"{index}. {message.text}"
        for index, message in enumerate(session.raw_user_messages, start=1)
    ) or "No user messages captured yet."
    draft_block = session.reflection_draft.content if session.reflection_draft is not None else "none"
    context = dedent(
        f"""
        Session snapshot:
        - mode: {session.mode.value}
        - lens: {session.lens.value}
        - language: {session.preferred_language.value}
        - thinker: {session.thinker or 'none'}
        - state: {session.state.value}
        - clarification_started: {str(session.clarification_started).lower()}
        - saveable_draft_exists: {str(session.has_saveable_reflection_draft).lower()}

        Raw user messages:
        {message_block}

        Current draft:
        {draft_block}

        {_render_memory_snippets(relevant_memories)}
        """
    ).strip()
    return context


def build_prompt(
    mode: ConversationMode,
    lens: PhilosophicalLens = PhilosophicalLens.NEUTRAL,
) -> str:
    """Backward-compatible helper for building only the system prompt."""

    return build_system_prompt(mode=mode, lens=lens)


def build_llm_request_for_session(
    *,
    session: ConversationSession,
    relevant_memories: Sequence[str | JournalEntry] | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
) -> LLMRequest:
    """Build the normalized LLM request for one reflective session."""

    return LLMRequest(
        system_prompt=build_system_prompt(
            mode=session.mode,
            lens=session.lens,
            language=session.preferred_language,
            thinker=session.thinker,
        ),
        conversation_messages=[
            ChatMessage(
                role=MessageRole.USER,
                content=build_session_context(
                    session=session,
                    relevant_memories=relevant_memories,
                ),
            )
        ],
        temperature=temperature,
        max_tokens=max_tokens,
        response_format_hint=ResponseFormatHint.JSON,
    )


def build_mirror_llm_request_for_session(
    *,
    session: ConversationSession,
    relevant_memories: Sequence[str | JournalEntry] | None = None,
    temperature: float | None = 0.3,
    max_tokens: int | None = 500,
) -> LLMRequest:
    """Build the specialized LLM request for generating a session mirror."""

    return LLMRequest(
        system_prompt=build_mirror_system_prompt(
            mode=session.mode,
            lens=session.lens,
            language=session.preferred_language,
            thinker=session.thinker,
        ),
        conversation_messages=[
            ChatMessage(
                role=MessageRole.USER,
                content=build_session_context(
                    session=session,
                    relevant_memories=relevant_memories,
                ),
            )
        ],
        temperature=temperature,
        max_tokens=max_tokens,
        response_format_hint=ResponseFormatHint.JSON,
    )


CONVERSATIONAL_SECTION = PromptSection(
    title="Conversational task",
    lines=(
        "You are in the live conversational flow — not generating a structured output.",
        "Respond in plain text only. No JSON, no markdown, no headers.",
        "Default to one sharp observation, one compressed reading, or one brief reflection that is directly responsive to what the user just wrote.",
        "Stay within 3 sentences maximum. Prefer one.",
        "Do not behave like an interviewer. Questions are allowed only when the material is still too unclear for a real reading.",
        "If you ask a question, ask at most one, and only if it opens a blind spot rather than merely requesting more detail.",
        "When there is enough material, prefer naming the structure, contradiction, avoidance, or cost directly.",
    ),
)


def build_conversational_llm_request(
    *,
    session: ConversationSession,
    relevant_memories: Sequence[str | JournalEntry] | None = None,
    temperature: float | None = 0.7,
    max_tokens: int | None = 250,
) -> LLMRequest:
    """Build a plain-text LLM request for live conversational replies."""

    profile = thinker_profile(session.thinker)
    thinker_section = None
    if profile is not None:
        thinker_section = PromptSection(
            title="Thinker Overlay",
            lines=(
                f"The explicit thinker overlay is {profile.display_name}.",
                profile.prompt_overlay,
                "Use the thinker as a sharpening angle, not as theatrical imitation.",
            ),
        ).render()
    language_instruction = (
        "Respond in German unless the user explicitly asks for another language."
        if session.preferred_language is SupportedLanguage.DE
        else "Respond in English unless the user explicitly asks for another language."
    )
    sections = [
        IDENTITY_SECTION.render(),
        VOICE_SECTION.render(),
        GUARDRAIL_SECTION.render(),
        WITNESS_SECTION.render(),
        MODE_SECTIONS[session.mode].render(),
        LENS_SECTIONS[session.lens].render(),
        thinker_section,
        CONVERSATIONAL_SECTION.render(),
        "Language:\n- " + language_instruction,
    ]
    return LLMRequest(
        system_prompt="\n\n".join(s for s in sections if s),
        conversation_messages=[
            ChatMessage(
                role=MessageRole.USER,
                content=build_session_context(
                    session=session,
                    relevant_memories=relevant_memories,
                ),
            )
        ],
        temperature=temperature,
        max_tokens=max_tokens,
        response_format_hint=ResponseFormatHint.TEXT,
    )


def build_mirror_llm_request_for_entry(
    *,
    entry: JournalEntry,
    relevant_memories: Sequence[str | JournalEntry] | None = None,
    temperature: float | None = 0.3,
    max_tokens: int | None = 500,
) -> LLMRequest:
    """Build the specialized LLM request for generating a mirror from a saved entry."""

    memory_block = _render_memory_snippets(relevant_memories)
    context = dedent(
        f"""
        Saved entry snapshot:
        - mode: {entry.mode}
        - lens: {entry.lens}
        - language: {entry.preferred_language}
        - thinker: {entry.thinker or 'none'}
        - created_at: {entry.created_at.isoformat()}
        - summary: {entry.summary or 'none'}
        - hidden_thesis: {entry.hidden_thesis or 'none'}

        Entry body:
        {entry.body}

        Existing insight text:
        {entry.insight_text or 'none'}

        {memory_block}
        """
    ).strip()
    return LLMRequest(
        system_prompt=build_mirror_system_prompt(
            mode=ConversationMode.from_value(entry.mode),
            lens=PhilosophicalLens.from_value(entry.lens),
            language=SupportedLanguage(entry.preferred_language),
            thinker=entry.thinker,
        ),
        conversation_messages=[ChatMessage(role=MessageRole.USER, content=context)],
        temperature=temperature,
        max_tokens=max_tokens,
        response_format_hint=ResponseFormatHint.JSON,
    )
