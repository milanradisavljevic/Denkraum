"""Session manager orchestration for Denkraum's reflective lifecycle."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

from denkraum.conversation.models import (
    ConversationSession,
    RawUserMessage,
    ReflectionDraft,
    SessionAction,
    SessionResponse,
    SessionState,
    utc_now,
)
from denkraum.conversation.modes import (
    ConversationMode,
    PhilosophicalLens,
    get_mode_profile,
    thinker_profile,
)
from denkraum.conversation.state_machine import StateMachineEvent, transition_state
from denkraum.language import SupportedLanguage, yes_no
from denkraum.memory.models import JournalEntry
from denkraum.memory.repository import MemoryRepository


@dataclass(slots=True)
class SessionManager:
    """Track and advance one active reflective session per authorized user."""

    default_mode: ConversationMode | None = ConversationMode.DEEP
    default_lens: PhilosophicalLens = PhilosophicalLens.NEUTRAL
    default_language: SupportedLanguage = SupportedLanguage.DE
    repository: MemoryRepository | None = None
    _sessions: dict[int, ConversationSession] = field(default_factory=dict)

    def get(self, user_id: int) -> ConversationSession | None:
        """Return the current session for a user if one exists."""

        return self._sessions.get(user_id)

    def start_session(
        self,
        user_id: int,
        mode: ConversationMode | None = None,
        lens: PhilosophicalLens | None = None,
        preferred_language: SupportedLanguage | None = None,
        thinker: str | None = None,
        timestamp: datetime | None = None,
    ) -> SessionResponse:
        """Start a fresh session in capturing state."""

        started_at = timestamp or utc_now()
        resolved_mode = mode or self.default_mode or ConversationMode.DEEP
        resolved_lens = lens or self.default_lens
        resolved_language = preferred_language or self.default_language
        transition = transition_state(
            mode=resolved_mode,
            current_state=SessionState.IDLE,
            event=StateMachineEvent.START,
        )
        session = ConversationSession(
            user_id=user_id,
            mode=resolved_mode,
            lens=resolved_lens,
            preferred_language=resolved_language,
            thinker=thinker,
            state=transition.next_state,
            clarification_started=transition.clarification_started,
            has_saveable_reflection_draft=transition.has_saveable_reflection_draft,
            started_at=started_at,
            updated_at=started_at,
        )
        if self.repository is not None:
            stored = self.repository.create_session(session)
            session.persistent_session_id = stored.session_id
        self._sessions[user_id] = session
        profile = get_mode_profile(resolved_mode)
        return SessionResponse(
            action=SessionAction.SESSION_STARTED,
            text=self._mode_header(session, mode_changed=False),
            follow_up_prompt=self._localized_profile_text(session, profile.opening_text),
            state=session.state,
            session=session,
            session_was_created=True,
        )

    def ensure_session(
        self,
        user_id: int,
        mode: ConversationMode | None = None,
        lens: PhilosophicalLens | None = None,
        preferred_language: SupportedLanguage | None = None,
    ) -> ConversationSession:
        """Return an active session, creating a new one when needed."""

        session = self.get(user_id)
        if session is None or session.state.is_terminal:
            self.start_session(
                user_id=user_id,
                mode=mode,
                lens=lens,
                preferred_language=preferred_language,
            )
            return self._sessions[user_id]
        return session

    def set_mode(
        self,
        user_id: int,
        mode: ConversationMode,
        lens: PhilosophicalLens | None = None,
        preferred_language: SupportedLanguage | None = None,
        timestamp: datetime | None = None,
    ) -> SessionResponse:
        """Create or update the user's active mode."""

        session = self.ensure_session(
            user_id=user_id,
            mode=mode,
            lens=lens,
            preferred_language=preferred_language,
        )
        session.mode = mode
        if lens is not None:
            session.lens = lens
        if preferred_language is not None:
            session.preferred_language = preferred_language
        session.updated_at = timestamp or utc_now()
        if session.message_count == 0:
            session.state = SessionState.CAPTURING
            session.has_saveable_reflection_draft = False
            session.reflection_draft = None
        else:
            transition = transition_state(
                mode=session.mode,
                current_state=session.state,
                event=StateMachineEvent.RECEIVE_MESSAGE,
                message_count=session.message_count,
                clarification_started=session.clarification_started,
                has_saveable_reflection_draft=session.has_saveable_reflection_draft,
            )
            self._apply_transition(session=session, transition=transition, timestamp=session.updated_at)
        self._persist_session_state(session)
        profile = get_mode_profile(session.mode)
        return SessionResponse(
            action=SessionAction.MODE_UPDATED,
            text=self._mode_header(session, mode_changed=True),
            follow_up_prompt=(
                self._localized_profile_text(session, profile.opening_text)
                if session.message_count == 0
                else None
            ),
            state=session.state,
            session=session,
        )

    def set_lens(
        self,
        user_id: int,
        lens: PhilosophicalLens,
        mode: ConversationMode | None = None,
        preferred_language: SupportedLanguage | None = None,
        timestamp: datetime | None = None,
    ) -> SessionResponse:
        """Create or update the active philosophical lens."""

        session = self.ensure_session(
            user_id=user_id,
            mode=mode,
            lens=lens,
            preferred_language=preferred_language,
        )
        session.lens = lens
        session.thinker = None
        if preferred_language is not None:
            session.preferred_language = preferred_language
        session.updated_at = timestamp or utc_now()
        self._persist_session_state(session)
        return SessionResponse(
            action=SessionAction.LENS_UPDATED,
            text=self._lens_changed_text(session),
            state=session.state,
            session=session,
        )

    def set_thinker(
        self,
        user_id: int,
        thinker: str | None,
        *,
        mode: ConversationMode | None = None,
        preferred_language: SupportedLanguage | None = None,
        timestamp: datetime | None = None,
    ) -> SessionResponse:
        """Create or update the active thinker overlay."""

        profile = thinker_profile(thinker)
        session = self.ensure_session(
            user_id=user_id,
            mode=mode,
            lens=profile.lens if profile is not None else None,
            preferred_language=preferred_language,
        )
        session.thinker = thinker
        if profile is not None:
            session.lens = profile.lens
        if preferred_language is not None:
            session.preferred_language = preferred_language
        session.updated_at = timestamp or utc_now()
        self._persist_session_state(session)
        return SessionResponse(
            action=SessionAction.THINKER_UPDATED,
            text=self._thinker_changed_text(session),
            state=session.state,
            session=session,
        )

    def handle_user_message(
        self,
        user_id: int,
        text: str,
        preferred_language: SupportedLanguage | None = None,
        timestamp: datetime | None = None,
    ) -> SessionResponse:
        """Capture a user message and advance the session lifecycle."""

        stripped = text.strip()
        if not stripped:
            session = self.get(user_id)
            state = session.state if session is not None else SessionState.IDLE
            language = preferred_language or (session.preferred_language if session else self.default_language)
            return SessionResponse(
                action=SessionAction.NOOP,
                text=(
                    "Schreib einen Gedanken, wenn du bereit bist."
                    if language is SupportedLanguage.DE
                    else "Write a thought when you are ready."
                ),
                state=state,
                session=session,
            )

        session = self.get(user_id)
        created = False
        if session is None or session.state.is_terminal:
            if self.default_mode is None:
                language = preferred_language or self.default_language
                return SessionResponse(
                    action=SessionAction.MODE_PROMPTED,
                    text=(
                        "Wahle zuerst einen Modus: /quick, /deep oder /weekly."
                        if language is SupportedLanguage.DE
                        else "Choose a mode first: /quick, /deep, or /weekly."
                    ),
                    state=SessionState.IDLE,
                    session=None,
                )
            created_response = self.start_session(
                user_id=user_id,
                preferred_language=preferred_language,
            )
            session = created_response.session
            created = True

        assert session is not None
        now = timestamp or utc_now()
        if preferred_language is not None:
            session.preferred_language = preferred_language
        message = RawUserMessage(text=stripped, created_at=now)
        session.raw_user_messages.append(message)
        session.last_user_message_at = now
        self._ensure_persistent_session(session)
        if self.repository is not None and session.persistent_session_id is not None:
            self.repository.append_message_to_session(session.persistent_session_id, message)

        transition = transition_state(
            mode=session.mode,
            current_state=session.state,
            event=StateMachineEvent.RECEIVE_MESSAGE,
            message_count=session.message_count,
            clarification_started=session.clarification_started,
            has_saveable_reflection_draft=session.has_saveable_reflection_draft,
        )
        self._apply_transition(session=session, transition=transition, timestamp=now)
        self._persist_session_state(session)
        return self._build_message_response(session=session, session_was_created=created)

    def save_session(self, user_id: int, timestamp: datetime | None = None) -> SessionResponse:
        """Mark the active session as completed if a draft exists."""

        session = self.get(user_id)
        if session is None:
            return SessionResponse(
                action=SessionAction.NOOP,
                text="Keine aktive Session zum Speichern.",
                state=SessionState.IDLE,
                session=None,
            )

        if not session.has_saveable_reflection_draft:
            return SessionResponse(
                action=SessionAction.NOOP,
                text=(
                    "Es gibt noch nicht genug Material zum Speichern."
                    if session.preferred_language is SupportedLanguage.DE
                    else "There is not enough material to save yet."
                ),
                state=session.state,
                session=session,
            )

        transition = transition_state(
            mode=session.mode,
            current_state=session.state,
            event=StateMachineEvent.SAVE,
            message_count=session.message_count,
            clarification_started=session.clarification_started,
            has_saveable_reflection_draft=session.has_saveable_reflection_draft,
        )
        now = timestamp or utc_now()
        self._apply_transition(session=session, transition=transition, timestamp=now)
        session.completed_at = now
        entry: JournalEntry | None = None
        if self.repository is not None:
            entry = self.repository.finalize_session(session)
            session.finalized_entry_id = entry.entry_id
        return SessionResponse(
            action=SessionAction.SAVED,
            text=self._saved_text(session),
            state=session.state,
            session=session,
        )

    def cancel_session(self, user_id: int, timestamp: datetime | None = None) -> SessionResponse:
        """Cancel the current session without deleting its captured material."""

        session = self.get(user_id)
        if session is None:
            return SessionResponse(
                action=SessionAction.NOOP,
                text="Keine aktive Session zum Abbrechen.",
                state=SessionState.IDLE,
                session=None,
            )

        now = timestamp or utc_now()
        transition = transition_state(
            mode=session.mode,
            current_state=session.state,
            event=StateMachineEvent.CANCEL,
            message_count=session.message_count,
            clarification_started=session.clarification_started,
            has_saveable_reflection_draft=session.has_saveable_reflection_draft,
        )
        self._apply_transition(session=session, transition=transition, timestamp=now)
        session.cancelled_at = now
        self._persist_session_state(session)
        return SessionResponse(
            action=SessionAction.CANCELLED,
            text=(
                "Session abgebrochen. Starte neu mit /quick, /deep oder /weekly."
                if session.preferred_language is SupportedLanguage.DE
                else "Session cancelled. Start again with /quick, /deep, or /weekly."
            ),
            state=session.state,
            session=session,
        )

    def reset_session(self, user_id: int) -> SessionResponse:
        """Remove the current session entirely."""

        session = self._sessions.pop(user_id, None)
        if session is not None and self.repository is not None and not session.state.is_terminal:
            session.state = SessionState.CANCELLED
            session.cancelled_at = utc_now()
            session.updated_at = session.cancelled_at
            self._persist_session_state(session)
        if session is not None and session.preferred_language is SupportedLanguage.EN:
            text = "Session cleared."
        else:
            text = "Session geleert." if session is not None else "Keine aktive Session zum Leeren."
        return SessionResponse(
            action=SessionAction.RESET,
            text=text,
            state=SessionState.IDLE,
            session=None,
        )

    def inspect_session(self, user_id: int) -> SessionResponse:
        """Return an inspectable status view for the user's current session."""

        session = self.get(user_id)
        if session is None:
            return SessionResponse(
                action=SessionAction.STATUS,
                text="Keine aktive Session.\nModus: keiner\nLinse: keine\nState: idle",
                state=SessionState.IDLE,
                session=None,
            )

        return SessionResponse(
            action=SessionAction.STATUS,
            text=self._status_text(session),
            state=session.state,
            session=session,
        )

    def can_generate_mirror(self, user_id: int) -> bool:
        """Return whether the user's current session has enough material for a mirror."""

        from denkraum.insights.dialectical_mirror import can_generate_mirror_from_session

        return can_generate_mirror_from_session(self.get(user_id))

    def latest_saved_entry(self, user_id: int) -> JournalEntry | None:
        """Return the most recent saved entry when persistence is available."""

        if self.repository is None:
            return None
        entries = self.repository.fetch_recent_entries(user_id=user_id, limit=1)
        return entries[0] if entries else None

    def _apply_transition(
        self,
        *,
        session: ConversationSession,
        transition,
        timestamp: datetime,
    ) -> None:
        """Apply a pure state transition to a mutable session object."""

        session.state = transition.next_state
        session.clarification_started = transition.clarification_started
        session.has_saveable_reflection_draft = transition.has_saveable_reflection_draft
        session.updated_at = timestamp
        if session.has_saveable_reflection_draft:
            session.reflection_draft = self._build_reflection_draft(session=session, timestamp=timestamp)
        elif session.state not in {SessionState.COMPLETED, SessionState.CANCELLED}:
            session.reflection_draft = None

    def _build_reflection_draft(
        self,
        *,
        session: ConversationSession,
        timestamp: datetime,
    ) -> ReflectionDraft:
        """Create a deterministic placeholder draft from captured material."""

        message_preview = " | ".join(message.text for message in session.raw_user_messages[-3:])
        if session.preferred_language is SupportedLanguage.DE:
            draft_text = (
                f"Entwurfsplatzhalter fur den Modus {session.mode.value} unter der Linse {session.lens.value}.\n"
                f"Erfasste Nachrichten: {session.message_count}\n"
                f"Letztes Material: {message_preview}"
            )
            summary = f"{session.mode.label}-Reflexion mit {session.message_count} erfassten Nachricht(en)."
        else:
            draft_text = (
                f"Draft placeholder for {session.mode.value} mode under the {session.lens.value} lens.\n"
                f"Captured messages: {session.message_count}\n"
                f"Recent material: {message_preview}"
            )
            summary = f"{session.mode.label} reflection with {session.message_count} captured message(s)."
        if session.reflection_draft is None:
            return ReflectionDraft(
                summary=summary,
                insight_text=draft_text,
                created_at=timestamp,
                updated_at=timestamp,
            )
        session.reflection_draft.summary = summary
        session.reflection_draft.insight_text = draft_text
        session.reflection_draft.updated_at = timestamp
        return session.reflection_draft

    def _build_message_response(
        self,
        *,
        session: ConversationSession,
        session_was_created: bool,
    ) -> SessionResponse:
        """Build a renderable response from the updated session state."""

        profile = get_mode_profile(session.mode)
        base_text = self._captured_text(session)

        if session.state is SessionState.CLARIFYING:
            return SessionResponse(
                action=SessionAction.CLARIFICATION_REQUESTED,
                text=base_text,
                follow_up_prompt=self._localized_profile_text(session, profile.clarification_prompt),
                state=session.state,
                session=session,
                session_was_created=session_was_created,
            )

        if session.state is SessionState.REFLECTING:
            return SessionResponse(
                action=SessionAction.REFLECTION_ADVANCED,
                text=base_text,
                follow_up_prompt=self._localized_profile_text(session, profile.reflection_prompt),
                state=session.state,
                session=session,
                session_was_created=session_was_created,
            )

        if session.state is SessionState.READY_TO_SAVE:
            return SessionResponse(
                action=SessionAction.READY_TO_SAVE,
                text=base_text,
                follow_up_prompt=self._localized_profile_text(session, profile.ready_prompt),
                state=session.state,
                session=session,
                session_was_created=session_was_created,
            )

        return SessionResponse(
            action=SessionAction.MESSAGE_CAPTURED,
            text=base_text,
            state=session.state,
            session=session,
            session_was_created=session_was_created,
        )

    def _ensure_persistent_session(self, session: ConversationSession) -> None:
        """Persist the session row when a repository is configured."""

        if self.repository is None or session.persistent_session_id is not None:
            return
        stored = self.repository.create_session(session)
        session.persistent_session_id = stored.session_id

    def _persist_session_state(self, session: ConversationSession) -> None:
        """Persist the latest session state when a repository is configured."""

        if self.repository is None:
            return
        self.repository.update_session(session)

    def _localized_profile_text(
        self,
        session: ConversationSession,
        english_text: str,
    ) -> str:
        german_overrides = {
            "Quick mode is active. Send a compact thought and we will move fast.": (
                "Quick-Modus ist aktiv. Schick einen knappen Gedanken, dann gehen wir schnell vor."
            ),
            "Deep mode is active. Bring the knot, not the polished version.": (
                "Deep-Modus ist aktiv. Bring den Knoten, nicht die polierte Version."
            ),
            "Weekly mode is active. Bring the patterns, not just a single moment.": (
                "Weekly-Modus ist aktiv. Bring die Muster, nicht nur einen einzelnen Moment."
            ),
            "What part of this has the most pressure, contradiction, or uncertainty?": (
                "Welcher Teil davon tragt am meisten Druck, Widerspruch oder Ungewissheit?"
            ),
            "There is enough material for a real reading now. This looks less like confusion than a recurring conflict with a cost. You can go one layer deeper or move toward saving soon.": (
                "Hier ist jetzt genug Material fur eine echte Lesart. Das wirkt weniger wie Verwirrung als wie ein wiederkehrender Konflikt mit einem Preis. Du kannst noch eine Schicht tiefer gehen oder bald speichern."
            ),
            "Deep mode now has enough material for a saveable entry. The core pattern is already visible; it only needs to be said cleanly.": (
                "Deep-Modus hat jetzt genug Material fur einen speicherbaren Eintrag. Das Kernmuster ist schon sichtbar; es muss nur noch sauber gesagt werden."
            ),
            "What theme, tension, or repeated experience defined the week most clearly?": (
                "Welches Thema, welche Spannung oder welche Wiederholung hat die Woche am klarsten gepragt?"
            ),
            "A weekly pattern is emerging. Add more signals if needed, or move toward synthesis.": (
                "Ein Wochenmuster wird sichtbar. Du kannst noch Signale hinzufugen oder zur Synthese ubergehen."
            ),
            "Weekly mode now has enough material for a saveable weekly reflection draft.": (
                "Weekly-Modus hat jetzt genug Material fur einen speicherbaren Wochenentwurf."
            ),
        }
        if session.preferred_language is SupportedLanguage.DE:
            return german_overrides.get(english_text, english_text)
        return english_text

    def _mode_header(self, session: ConversationSession, *, mode_changed: bool) -> str:
        if session.preferred_language is SupportedLanguage.DE:
            label = f"Modus: {session.mode.value}"
            if session.thinker:
                label += f" · Denker: {session.thinker}"
            return label
        label = f"Mode: {session.mode.value}"
        if session.thinker:
            label += f" · Thinker: {session.thinker}"
        return label

    def _captured_text(self, session: ConversationSession) -> str:
        return ""

    def _lens_changed_text(self, session: ConversationSession) -> str:
        if session.preferred_language is SupportedLanguage.DE:
            return f"Linse: {session.lens.value}"
        return f"Lens: {session.lens.value}"

    def _thinker_changed_text(self, session: ConversationSession) -> str:
        if session.thinker is None:
            return (
                "Denker-Overlay entfernt."
                if session.preferred_language is SupportedLanguage.DE
                else "Thinker cleared."
            )
        if session.preferred_language is SupportedLanguage.DE:
            return f"Denker: {session.thinker} · Linse: {session.lens.value}"
        return f"Thinker: {session.thinker} · Lens: {session.lens.value}"

    def _saved_text(self, session: ConversationSession) -> str:
        if session.preferred_language is SupportedLanguage.DE:
            return "Gespeichert."
        return "Saved."

    def _status_text(self, session: ConversationSession) -> str:
        if session.preferred_language is SupportedLanguage.DE:
            return "\n".join(
                [
                    f"Modus: {session.mode.value}",
                    f"Linse: {session.lens.value}",
                    f"State: {session.state.value}",
                    f"Sprache: {session.preferred_language.value}",
                    f"Denker: {session.thinker or 'keiner'}",
                    f"Nachrichten: {session.message_count}",
                    f"Klarung gestartet: {yes_no(session.clarification_started, session.preferred_language)}",
                    f"Speicherbarer Entwurf: {yes_no(session.has_saveable_reflection_draft, session.preferred_language)}",
                ]
            )
        return (
            f"Mode: {session.mode.value}\n"
            f"Lens: {session.lens.value}\n"
            f"State: {session.state.value}\n"
            f"Language: {session.preferred_language.value}\n"
            f"Thinker: {session.thinker or 'none'}\n"
            f"Messages: {session.message_count}\n"
            f"Clarification started: {yes_no(session.clarification_started, session.preferred_language)}\n"
            f"Saveable draft: {yes_no(session.has_saveable_reflection_draft, session.preferred_language)}"
        )
