from __future__ import annotations

from denkraum.conversation.models import SessionState
from denkraum.conversation.modes import ConversationMode
from denkraum.conversation.state_machine import (
    StateMachineEvent,
    next_mode,
    resolve_message_state,
    transition_state,
)


def test_next_mode_cycles_in_order():
    assert next_mode(ConversationMode.QUICK) is ConversationMode.DEEP
    assert next_mode(ConversationMode.DEEP) is ConversationMode.WEEKLY
    assert next_mode(ConversationMode.WEEKLY) is ConversationMode.QUICK


def test_quick_mode_reaches_ready_to_save_after_one_message():
    transition = transition_state(
        mode=ConversationMode.QUICK,
        current_state=SessionState.CAPTURING,
        event=StateMachineEvent.RECEIVE_MESSAGE,
        message_count=1,
    )

    assert transition.next_state is SessionState.READY_TO_SAVE
    assert transition.has_saveable_reflection_draft is True
    assert transition.clarification_started is False


def test_deep_mode_progresses_from_clarifying_to_ready():
    assert resolve_message_state(ConversationMode.DEEP, 1) is SessionState.CLARIFYING
    assert resolve_message_state(ConversationMode.DEEP, 2) is SessionState.REFLECTING
    assert resolve_message_state(ConversationMode.DEEP, 3) is SessionState.READY_TO_SAVE


def test_weekly_mode_requires_more_material_before_ready():
    assert resolve_message_state(ConversationMode.WEEKLY, 1) is SessionState.CLARIFYING
    assert resolve_message_state(ConversationMode.WEEKLY, 2) is SessionState.REFLECTING
    assert resolve_message_state(ConversationMode.WEEKLY, 3) is SessionState.REFLECTING
    assert resolve_message_state(ConversationMode.WEEKLY, 4) is SessionState.READY_TO_SAVE


def test_save_only_completes_when_draft_exists():
    stuck = transition_state(
        mode=ConversationMode.DEEP,
        current_state=SessionState.REFLECTING,
        event=StateMachineEvent.SAVE,
        message_count=2,
        has_saveable_reflection_draft=False,
    )
    completed = transition_state(
        mode=ConversationMode.DEEP,
        current_state=SessionState.READY_TO_SAVE,
        event=StateMachineEvent.SAVE,
        message_count=3,
        has_saveable_reflection_draft=True,
    )

    assert stuck.next_state is SessionState.REFLECTING
    assert completed.next_state is SessionState.COMPLETED
