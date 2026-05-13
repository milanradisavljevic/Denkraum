from __future__ import annotations

from denkraum.conversation.models import ConversationSession, RawUserMessage, SessionState
from denkraum.conversation.modes import ConversationMode, PhilosophicalLens, get_mode_profile
from denkraum.conversation.prompts import (
    build_conversational_llm_request,
    build_llm_request_for_session,
    build_session_context,
    build_system_prompt,
)
from denkraum.llm.base import ResponseFormatHint
from denkraum.memory.models import JournalEntry


def make_session(mode: ConversationMode, lens: PhilosophicalLens) -> ConversationSession:
    session = ConversationSession(
        user_id=1,
        mode=mode,
        lens=lens,
        state=SessionState.REFLECTING,
        clarification_started=True,
    )
    session.raw_user_messages.append(RawUserMessage(text="I keep postponing the same hard decision."))
    session.raw_user_messages.append(RawUserMessage(text="Part of me calls it caution, but it feels more like avoidance."))
    return session


def test_system_prompt_reflects_mode_and_lens_voice():
    prompt = build_system_prompt(
        mode=ConversationMode.DEEP,
        lens=PhilosophicalLens.SKEPTICAL,
    )

    assert "You are Denkraum" in prompt
    assert "Memory and witness" in prompt
    assert "Deep mode should surface tension" in prompt
    assert "hidden premises" in prompt or "certainty" in prompt.lower()
    assert "Warmth through precision" in prompt
    assert "Output Contract" in prompt


def test_session_context_includes_messages_and_memories():
    session = make_session(ConversationMode.WEEKLY, PhilosophicalLens.STOIC)
    memories = [
        "Earlier note: you keep calling delay prudence when it is really fear.",
        JournalEntry(
            entry_id=3,
            session_id=2,
            user_id=1,
            mode="deep",
            lens="neutral",
            body="A previous reflection about overcommitting.",
            summary="Overcommitting creates false peace and delayed resentment.",
        ),
    ]

    context = build_session_context(session=session, relevant_memories=memories)

    assert "mode: weekly" in context
    assert "lens: stoic" in context
    assert "I keep postponing the same hard decision." in context
    assert "Earlier note:" in context
    assert "[deep/neutral]" in context


def test_llm_request_builder_sets_json_response_hint():
    session = make_session(ConversationMode.QUICK, PhilosophicalLens.ABSURDIST)

    request = build_llm_request_for_session(session=session, relevant_memories=["Memory snippet"])

    assert request.system_prompt
    assert request.response_format_hint is not None
    assert request.conversation_messages[0].content.startswith("Session snapshot:")


def test_stoic_lens_section_contains_control_concept():
    prompt = build_system_prompt(
        mode=ConversationMode.DEEP,
        lens=PhilosophicalLens.STOIC,
    )
    assert "control" in prompt.lower() or "power" in prompt.lower()
    assert "circumstance" in prompt.lower() or "outcome" in prompt.lower()


def test_existentialist_lens_section_names_bad_faith():
    prompt = build_system_prompt(
        mode=ConversationMode.DEEP,
        lens=PhilosophicalLens.EXISTENTIALIST,
    )
    assert "bad faith" in prompt.lower() or "freedom" in prompt.lower()
    assert "concrete" in prompt.lower()


def test_camus_thinker_overlay_contains_revolt():
    prompt = build_system_prompt(
        mode=ConversationMode.DEEP,
        lens=PhilosophicalLens.ABSURDIST,
        thinker="camus",
    )
    assert "revolt" in prompt.lower() or "absurd hero" in prompt.lower()


def test_kierkegaard_thinker_overlay_names_stages():
    prompt = build_system_prompt(
        mode=ConversationMode.DEEP,
        lens=PhilosophicalLens.EXISTENTIALIST,
        thinker="kierkegaard",
    )
    assert "aesthetic" in prompt.lower() or "anxiety" in prompt.lower()


def test_conversational_llm_request_uses_text_format():
    session = make_session(ConversationMode.DEEP, PhilosophicalLens.STOIC)
    request = build_conversational_llm_request(session=session)

    assert request.system_prompt
    assert request.response_format_hint is ResponseFormatHint.TEXT
    assert "Output Contract" not in request.system_prompt
    assert "saveable_entry" not in request.system_prompt  # no JSON contract fields
    assert "Memory and witness" in request.system_prompt
    assert "plain text" in request.system_prompt.lower()
    assert "Do not behave like an interviewer" in request.system_prompt
    assert "Questions are allowed only" in request.system_prompt


def test_montaigne_thinker_overlay_contains_skeptical_question():
    prompt = build_system_prompt(
        mode=ConversationMode.DEEP,
        lens=PhilosophicalLens.SKEPTICAL,
        thinker="montaigne",
    )
    assert "experience" in prompt.lower() or "sais-je" in prompt.lower() or "certainty" in prompt.lower()


def test_mode_profiles_use_new_user_facing_copy():
    quick = get_mode_profile(ConversationMode.QUICK)
    deep = get_mode_profile(ConversationMode.DEEP)
    weekly = get_mode_profile(ConversationMode.WEEKLY)

    assert quick.opening_text == "Was liegt an? Kurz und direkt."
    assert deep.opening_text == "Bring den Knoten. Nicht die aufgeraumte Version davon."
    assert "echter Konflikt" in deep.clarification_prompt
    assert "ungern ganz aussprichst" in deep.clarification_prompt
    assert "real reading" in deep.reflection_prompt
    assert "saveable entry" in deep.ready_prompt
    assert "diese woche" in weekly.opening_text.lower()
    assert "muster" in weekly.clarification_prompt.lower()
