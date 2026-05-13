from __future__ import annotations

from denkraum.conversation.models import SessionAction, SessionState
from denkraum.conversation.modes import ConversationMode, PhilosophicalLens
from denkraum.conversation.session_manager import SessionManager


def test_mode_set_response_does_not_leak_internal_state():
    manager = SessionManager(default_mode=ConversationMode.DEEP)
    response = manager.set_mode(user_id=1, mode=ConversationMode.DEEP)

    assert "State:" not in response.render_text
    assert "state:" not in response.render_text
    assert "Linse:" not in response.render_text


def test_captured_text_does_not_prefix_message_response():
    manager = SessionManager(default_mode=ConversationMode.DEEP)
    response = manager.handle_user_message(user_id=1, text="I keep avoiding the hard decision.")

    assert "Erfasst." not in response.render_text
    assert "Captured." not in response.render_text
    assert "State:" not in response.render_text
    assert "Modus:" not in response.render_text


def test_save_response_is_concise():
    manager = SessionManager(default_mode=ConversationMode.QUICK)
    manager.handle_user_message(user_id=1, text="A thought.")
    response = manager.save_session(user_id=1)

    assert "State:" not in response.render_text
    assert "state:" not in response.render_text


def test_message_without_default_mode_prompts_for_mode_selection():
    manager = SessionManager(default_mode=None)

    response = manager.handle_user_message(user_id=1, text="I need to think.")

    assert response.action is SessionAction.MODE_PROMPTED
    assert response.state is SessionState.IDLE
    assert response.session is None


def test_quick_mode_flow_reaches_ready_to_save_immediately():
    manager = SessionManager(default_mode=ConversationMode.QUICK)

    response = manager.handle_user_message(user_id=1, text="I am overcomplicating a simple choice.")

    assert response.action is SessionAction.READY_TO_SAVE
    assert response.state is SessionState.READY_TO_SAVE
    assert response.session is not None
    assert response.session.message_count == 1
    assert response.session.has_saveable_reflection_draft is True


def test_deep_mode_flow_requests_clarification_then_becomes_saveable():
    manager = SessionManager(default_mode=ConversationMode.DEEP)
    manager.start_session(user_id=1, mode=ConversationMode.DEEP)

    first = manager.handle_user_message(user_id=1, text="I keep saying yes and resenting it.")
    second = manager.handle_user_message(user_id=1, text="The pressure is strongest with family.")
    third = manager.handle_user_message(user_id=1, text="I fear guilt more than I value honesty.")

    assert first.action is SessionAction.CLARIFICATION_REQUESTED
    assert first.state is SessionState.CLARIFYING
    assert second.action is SessionAction.REFLECTION_ADVANCED
    assert second.state is SessionState.REFLECTING
    assert third.action is SessionAction.READY_TO_SAVE
    assert third.state is SessionState.READY_TO_SAVE
    assert third.session is not None
    assert third.session.clarification_started is True
    assert third.session.reflection_draft is not None
    assert "echter Konflikt" in first.render_text
    assert "wiederkehrender Konflikt" in second.render_text
    assert "Kernmuster" in third.render_text


def test_weekly_mode_needs_four_messages_before_ready():
    manager = SessionManager(default_mode=ConversationMode.WEEKLY)
    manager.start_session(user_id=7, mode=ConversationMode.WEEKLY)

    states = []
    for text in (
        "This week felt scattered.",
        "Work kept leaking into evenings.",
        "I avoided one hard conversation.",
        "The same avoidance theme kept returning.",
    ):
        response = manager.handle_user_message(user_id=7, text=text)
        states.append(response.state)

    assert states == [
        SessionState.CLARIFYING,
        SessionState.REFLECTING,
        SessionState.REFLECTING,
        SessionState.READY_TO_SAVE,
    ]


def test_mode_and_lens_updates_are_explicit_and_inspectable():
    manager = SessionManager(default_mode=ConversationMode.DEEP)

    mode_response = manager.set_mode(user_id=10, mode=ConversationMode.WEEKLY)
    lens_response = manager.set_lens(user_id=10, lens=PhilosophicalLens.SKEPTICAL)
    status = manager.inspect_session(user_id=10)

    assert mode_response.action is SessionAction.MODE_UPDATED
    assert lens_response.action is SessionAction.LENS_UPDATED
    assert status.session is not None
    assert status.session.mode is ConversationMode.WEEKLY
    assert status.session.lens is PhilosophicalLens.SKEPTICAL
    assert "State: capturing" in status.text
    assert "Sprache: de" in status.text


def test_save_marks_session_completed_and_cancel_marks_cancelled():
    manager = SessionManager(default_mode=ConversationMode.QUICK)
    manager.handle_user_message(user_id=5, text="I know the decision already.")

    saved = manager.save_session(user_id=5)
    cancelled_manager = SessionManager(default_mode=ConversationMode.DEEP)
    cancelled_manager.start_session(user_id=9, mode=ConversationMode.DEEP)
    cancelled = cancelled_manager.cancel_session(user_id=9)

    assert saved.action is SessionAction.SAVED
    assert saved.state is SessionState.COMPLETED
    assert cancelled.action is SessionAction.CANCELLED
    assert cancelled.state is SessionState.CANCELLED
