from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from denkraum.bot.handlers import TelegramHandlers
from denkraum.config import Settings
from denkraum.conversation.models import ConversationSession, RawUserMessage, ReflectionDraft, SessionState
from denkraum.conversation.modes import ConversationMode, PhilosophicalLens
from denkraum.llm.base import BaseLLMAdapter, LLMRequest, LLMResponse, TokenUsage
from denkraum.memory.sqlite_store import SQLiteMemoryStore
from denkraum.voice.transcription import BaseTranscriptionProvider, TranscriptionResult


class StubTranscriptionProvider(BaseTranscriptionProvider):
    def __init__(self, text: str | None, *, ok: bool = True, error: str | None = None) -> None:
        super().__init__(provider_name="stub", model_name="stub-model")
        self._text = text
        self._ok = ok
        self._error = error

    async def transcribe(self, audio_path: Path) -> TranscriptionResult:
        return TranscriptionResult(
            ok=self._ok,
            text=self._text,
            provider=self.provider_name,
            model=self.model_name,
            latency_seconds=0.0,
            error=self._error,
        )


class StubLLMAdapter(BaseLLMAdapter):
    def __init__(
        self,
        *,
        text: str,
        provider_name: str = "stub",
        model_name: str = "stub-model",
    ) -> None:
        super().__init__(provider_name=provider_name, model=model_name, timeout_seconds=0.0)
        self.text = text

    async def generate(self, request: LLMRequest) -> LLMResponse:
        return LLMResponse(
            text=self.text,
            provider=self.provider_name,
            model=self.model,
            latency_seconds=0.0,
            token_usage=TokenUsage(input_tokens=0, output_tokens=0, total_tokens=0),
            raw_payload={"stub": True},
        )


class DummyUser:
    def __init__(self, user_id: int) -> None:
        self.id = user_id


class DummyVoice:
    def __init__(self, file_id: str) -> None:
        self.file_id = file_id


class DummyMessage:
    def __init__(self, *, text: str | None = None, voice: DummyVoice | None = None) -> None:
        self.text = text
        self.voice = voice
        self.replies: list[str] = []
        self.documents: list[tuple[str, str | None]] = []

    async def reply_text(self, text: str) -> None:
        self.replies.append(text)

    async def reply_document(self, document, caption: str | None = None) -> None:
        self.documents.append((document.filename, caption))


class DummyUpdate:
    def __init__(self, *, user_id: int, message: DummyMessage) -> None:
        self.effective_user = DummyUser(user_id)
        self.effective_message = message


class DummyTelegramFile:
    async def download_to_drive(self, custom_path: Path) -> Path:
        custom_path.parent.mkdir(parents=True, exist_ok=True)
        custom_path.write_bytes(b"voice-bytes")
        return custom_path


class DummyBot:
    async def get_file(self, file_id: str) -> DummyTelegramFile:
        return DummyTelegramFile()


class DummyContext:
    def __init__(self, *, args: list[str] | None = None) -> None:
        self.args = args or []
        self.bot = DummyBot()


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        telegram_bot_token="token",
        telegram_allowed_user_id=42,
        export_dir=tmp_path / "exports",
        database_path=tmp_path / "denkraum.db",
        voice_storage_dir=tmp_path / "voice",
        llm_provider="mock",
    )


def _seed_saved_entry(store: SQLiteMemoryStore) -> None:
    created_at = datetime(2026, 3, 17, 8, 0, tzinfo=UTC)
    session = ConversationSession(
        user_id=42,
        mode=ConversationMode.WEEKLY,
        lens=PhilosophicalLens.SKEPTICAL,
        state=SessionState.COMPLETED,
        started_at=created_at,
        updated_at=created_at,
        completed_at=created_at,
        has_saveable_reflection_draft=True,
    )
    session.raw_user_messages.append(
        RawUserMessage(text="I kept delaying one honest conversation.", created_at=created_at)
    )
    session.last_user_message_at = created_at
    session.reflection_draft = ReflectionDraft(
        summary="The week did not lack insight; it lacked a tolerated consequence.",
        hidden_thesis="Delay was serving the hope of a cleaner outcome.",
        insight_text="The week kept returning to postponed honesty.",
        relevant_memory_note="Earlier note: delay was fear dressed as prudence.",
        saveable_entry="The week circled one truth instead of resolving it.",
        score_metadata={
            "weekly_report": {
                "recurring_tensions": "Relief versus consequence.",
                "unfinished_questions": "What consequence still feels too expensive?",
                "repeated_emotional_signatures": "Delay, pressure, reluctant clarity.",
                "unwritten_sentence": "You keep asking time to solve what only a cleaner decision will solve.",
            }
        },
        created_at=created_at,
        updated_at=created_at,
    )
    store.finalize_session(session)


@pytest.mark.asyncio
async def test_handle_voice_transcribes_and_routes_into_session(tmp_path: Path):
    settings = _settings(tmp_path)
    store = SQLiteMemoryStore(settings.database_path)
    store.initialize()
    handlers = TelegramHandlers(settings=settings, memory_store=store)
    handlers.transcription_provider = StubTranscriptionProvider("I keep delaying a necessary conversation.")

    message = DummyMessage(voice=DummyVoice("voice-1"))
    update = DummyUpdate(user_id=42, message=message)

    await handlers.handle_voice(update, DummyContext())

    assert any("Transcribed voice note via stub." == reply for reply in message.replies)
    assert len(message.replies) >= 2  # transcription confirmation + conversational response
    assert (settings.voice_storage_dir / "42-voice-1.ogg").exists()


@pytest.mark.asyncio
async def test_export_recent_sends_markdown_document(tmp_path: Path):
    settings = _settings(tmp_path)
    store = SQLiteMemoryStore(settings.database_path)
    store.initialize()
    _seed_saved_entry(store)
    handlers = TelegramHandlers(settings=settings, memory_store=store)

    message = DummyMessage(text="/export_recent")
    update = DummyUpdate(user_id=42, message=message)

    await handlers.export_recent(update, DummyContext(args=["1"]))

    assert message.documents
    filename, caption = message.documents[0]
    assert filename.endswith(".md")
    assert caption == "1 letzte Eintrag exportiert."


@pytest.mark.asyncio
async def test_parliament_uses_active_session_material(tmp_path: Path):
    settings = _settings(tmp_path)
    store = SQLiteMemoryStore(settings.database_path)
    store.initialize()
    handlers = TelegramHandlers(settings=settings, memory_store=store)
    handlers.llm_adapter.canned_text = (
        "{"
        '"voices":['
        '{"label":"The avoidant one","wants":"temporary relief","fears":"irreversible consequence","decision":"delay the conversation"},'
        '{"label":"The honest one","wants":"a cleaner account of reality","fears":"drifting deeper into distortion","decision":"speak plainly tomorrow"}'
        '],'
        '"deciding_question":"Which voice can carry the cost without twisting the facts?"'
        "}"
    )
    handlers.parliament_service.adapter = handlers.llm_adapter
    handlers.sessions.handle_user_message(user_id=42, text="I keep delaying one conversation because I do not want the fallout.")
    handlers.sessions.handle_user_message(user_id=42, text="Another part of me knows the delay is making it worse.")
    handlers.sessions.handle_user_message(user_id=42, text="The pressure keeps rising because delay is pretending to be caution.")

    message = DummyMessage(text="/parliament")
    update = DummyUpdate(user_id=42, message=message)

    await handlers.parliament(update, DummyContext())

    assert message.replies
    assert "Internes Parlament" in message.replies[0]
    assert "The avoidant one" in message.replies[0]


@pytest.mark.asyncio
async def test_weekly_report_uses_weekly_adapter_not_conversation_adapter(tmp_path: Path):
    settings = _settings(tmp_path)
    store = SQLiteMemoryStore(settings.database_path)
    store.initialize()
    handlers = TelegramHandlers(settings=settings, memory_store=store)
    handlers.llm_adapter.canned_text = "LOCAL-CONVERSATION"
    handlers.weekly_adapter = handlers.weekly_insight_service.adapter = StubLLMAdapter(
        text=(
            "{"
            '"weekly_meta_insight":"The week kept returning to one avoided consequence.",'
            '"recurring_tensions":"Relief versus cost.",'
            '"unfinished_questions":"What cost are you still refusing?",'
            '"repeated_emotional_signatures":"Delay, pressure, reluctant clarity.",'
            '"unwritten_sentence":"Delay kept pretending to be care.",'
            '"saveable_entry":"The week did not need more analysis; it needed a tolerated cost."'
            "}"
        ),
        provider_name="openai",
        model_name="gpt-4o",
    )
    handlers.sessions.set_mode(
        user_id=42,
        mode=ConversationMode.WEEKLY,
        lens=PhilosophicalLens.SKEPTICAL,
    )
    handlers.sessions.handle_user_message(user_id=42, text="I delayed one honest conversation all week.")
    handlers.sessions.handle_user_message(user_id=42, text="The pressure kept returning every time I postponed it.")

    message = DummyMessage(text="/weekly_report")
    update = DummyUpdate(user_id=42, message=message)

    await handlers.weekly_report(update, DummyContext())

    assert message.replies
    assert "Wochenblick" in message.replies[0]
    assert "LOCAL-CONVERSATION" not in message.replies[0]


@pytest.mark.asyncio
async def test_runtime_status_lists_conversation_and_weekly_routes(tmp_path: Path):
    settings = _settings(tmp_path)
    store = SQLiteMemoryStore(settings.database_path)
    store.initialize()
    handlers = TelegramHandlers(settings=settings, memory_store=store)

    text = handlers._runtime_status_text(user_id=42, language=handlers._command_language(None))

    assert "Dialog-Provider" in text or "Conversation provider" in text
    assert "Weekly" in text


@pytest.mark.asyncio
async def test_process_text_input_surfaces_model_error_when_conversation_llm_fails(tmp_path: Path):
    settings = _settings(tmp_path)
    store = SQLiteMemoryStore(settings.database_path)
    store.initialize()
    handlers = TelegramHandlers(settings=settings, memory_store=store)
    handlers.llm_adapter = StubLLMAdapter(
        text="",
        provider_name="ollama",
        model_name="qwen3.5:27b",
    )

    async def _error_generate(request: LLMRequest) -> LLMResponse:
        return handlers.llm_adapter.error_response(error="ollama returned HTTP 404: page not found")

    handlers.llm_adapter.generate = _error_generate  # type: ignore[method-assign]

    rendered = await handlers._process_text_input(
        user_id=42,
        text="Ich komme bei derselben Frage nicht weiter.",
        language=handlers._command_language(None),
        prior_hidden_thesis=None,
        prior_relevant_memory=None,
        prior_weekly_summary=None,
    )

    assert "Modellantwort fehlt gerade" in rendered
    assert "404" in rendered
