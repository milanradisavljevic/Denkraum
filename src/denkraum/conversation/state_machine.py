"""Pure state transition helpers for the Denkraum session lifecycle."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from denkraum.conversation.models import SessionState
from denkraum.conversation.modes import ConversationMode, get_mode_profile


class StateMachineEvent(StrEnum):
    """Events that can move a session through its lifecycle."""

    START = "start"
    RECEIVE_MESSAGE = "receive_message"
    SAVE = "save"
    CANCEL = "cancel"
    RESET = "reset"


@dataclass(frozen=True, slots=True)
class StateTransition:
    """Result of a single deterministic state transition."""

    next_state: SessionState
    clarification_started: bool
    has_saveable_reflection_draft: bool


def next_mode(current: ConversationMode) -> ConversationMode:
    """Cycle through the current conversation modes in a stable order."""

    if current is ConversationMode.QUICK:
        return ConversationMode.DEEP
    if current is ConversationMode.DEEP:
        return ConversationMode.WEEKLY
    return ConversationMode.QUICK


def resolve_message_state(mode: ConversationMode, message_count: int) -> SessionState:
    """Return the lifecycle state implied by the current message count."""

    profile = get_mode_profile(mode)
    if message_count <= 0:
        return SessionState.CAPTURING
    if message_count >= profile.ready_threshold:
        return SessionState.READY_TO_SAVE
    if message_count >= profile.reflection_threshold:
        return SessionState.REFLECTING
    if profile.clarification_threshold > 0 and message_count >= profile.clarification_threshold:
        return SessionState.CLARIFYING
    return SessionState.CAPTURING


def transition_state(
    *,
    mode: ConversationMode,
    current_state: SessionState,
    event: StateMachineEvent,
    message_count: int = 0,
    clarification_started: bool = False,
    has_saveable_reflection_draft: bool = False,
) -> StateTransition:
    """Compute the next lifecycle state without mutating the session."""

    if event is StateMachineEvent.START:
        return StateTransition(
            next_state=SessionState.CAPTURING,
            clarification_started=False,
            has_saveable_reflection_draft=False,
        )

    if event is StateMachineEvent.RECEIVE_MESSAGE:
        next_state = resolve_message_state(mode=mode, message_count=message_count)
        profile = get_mode_profile(mode)
        clarification_flag = clarification_started or (
            profile.clarification_threshold > 0 and message_count >= profile.clarification_threshold
        )
        return StateTransition(
            next_state=next_state,
            clarification_started=clarification_flag,
            has_saveable_reflection_draft=next_state is SessionState.READY_TO_SAVE,
        )

    if event is StateMachineEvent.SAVE:
        next_state = (
            SessionState.COMPLETED
            if has_saveable_reflection_draft
            else current_state
        )
        return StateTransition(
            next_state=next_state,
            clarification_started=clarification_started,
            has_saveable_reflection_draft=(
                next_state is SessionState.COMPLETED or has_saveable_reflection_draft
            ),
        )

    if event is StateMachineEvent.CANCEL:
        return StateTransition(
            next_state=SessionState.CANCELLED,
            clarification_started=clarification_started,
            has_saveable_reflection_draft=has_saveable_reflection_draft,
        )

    return StateTransition(
        next_state=SessionState.IDLE,
        clarification_started=False,
        has_saveable_reflection_draft=False,
    )
