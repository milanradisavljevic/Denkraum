"""Telegram handlers for Denkraum commands and message routing."""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
from pathlib import Path

from telegram import BotCommand, InputFile, Update
from telegram.ext import Application, CommandHandler, ContextTypes, MessageHandler, filters

from denkraum.bot.auth import evaluate_user_access, get_effective_user_id
from denkraum.bot.commands import (
    COMMANDS,
    DEFAULT_LENS,
    LENS_CHOICES,
    command_help_text,
    format_lens_options,
    format_thinker_options,
    lens_description,
    normalize_lens,
    normalize_thinker,
    start_text,
    thinker_help_text,
)
from denkraum.bot.meta_router import route_meta_message
from denkraum.config import Settings
from denkraum.conversation.modes import ConversationMode, PhilosophicalLens, thinker_profile
from denkraum.conversation.session_manager import SessionManager
from denkraum.insights.dialectical_mirror import DialecticalMirrorService
from denkraum.insights.hidden_thesis import HiddenThesisService, should_attempt_hidden_thesis
from denkraum.insights.internal_parliament import (
    InternalParliamentService,
    can_generate_parliament_from_session,
)
from denkraum.insights.loop_detector import LoopDetectorService
from denkraum.insights.memory_recall import MemoryRecallService, WeeklyInsightService
from denkraum.llm.base import BaseLLMAdapter
from denkraum.llm.router import LLMRouter, LLMTask
from denkraum.export.markdown_export import export_recent_entries_markdown
from denkraum.language import SupportedLanguage, choose_reply_language, normalize_language
from denkraum.memory.repository import MemoryRepository
from denkraum.voice.transcription import (
    BaseTranscriptionProvider,
    TranscriptionManager,
    create_transcription_manager,
    create_transcription_provider,
)

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class TelegramHandlers:
    """Own the command and message handlers for one Denkraum runtime."""

    settings: Settings
    memory_store: MemoryRepository
    sessions: SessionManager = field(init=False)
    llm_adapter: BaseLLMAdapter = field(init=False)
    weekly_adapter: BaseLLMAdapter = field(init=False)
    llm_router: LLMRouter = field(init=False)
    transcription_provider: BaseTranscriptionProvider = field(init=False)
    transcription_manager: TranscriptionManager = field(init=False)
    mirror_service: DialecticalMirrorService = field(init=False)
    parliament_service: InternalParliamentService = field(init=False)
    hidden_thesis_service: HiddenThesisService = field(init=False)
    loop_detector_service: LoopDetectorService = field(init=False)
    memory_recall_service: MemoryRecallService = field(init=False)
    weekly_insight_service: WeeklyInsightService = field(init=False)

    def __post_init__(self) -> None:
        self.sessions = SessionManager(
            default_mode=ConversationMode.from_value(self.settings.default_conversation_mode),
            default_lens=DEFAULT_LENS,
            default_language=normalize_language(self.settings.default_language),
            repository=self.memory_store,
        )
        self.llm_router = LLMRouter(self.settings)
        self.llm_adapter = self.llm_router.select_adapter(LLMTask.CONVERSATION)
        self.weekly_adapter = self.llm_router.select_adapter(LLMTask.WEEKLY_SYNTHESIS)
        self.transcription_provider = create_transcription_provider(self.settings)
        self.transcription_manager = create_transcription_manager(self.settings)
        self.transcription_manager.provider = self.transcription_provider
        self.mirror_service = DialecticalMirrorService(
            adapter=self.llm_adapter,
            repository=self.memory_store,
        )
        self.parliament_service = InternalParliamentService(
            adapter=self.llm_adapter,
            repository=self.memory_store,
        )
        self.hidden_thesis_service = HiddenThesisService(
            adapter=self.llm_adapter,
            repository=self.memory_store,
        )
        self.loop_detector_service = LoopDetectorService(
            adapter=self.llm_adapter,
            repository=self.memory_store,
        )
        self.memory_recall_service = MemoryRecallService(repository=self.memory_store)
        self.weekly_insight_service = WeeklyInsightService(
            adapter=self.weekly_adapter,
            repository=self.memory_store,
            recall_service=self.memory_recall_service,
        )

    async def post_init(self, application: Application) -> None:
        """Register the visible bot commands with Telegram."""

        language = normalize_language(self.settings.default_language)
        await application.bot.set_my_commands(
            [BotCommand(command.name, command.description(language)) for command in COMMANDS]
        )

    def register(self, application: Application) -> None:
        """Attach command and message handlers to the Telegram application."""

        application.add_handler(CommandHandler("start", self.start))
        application.add_handler(CommandHandler("help", self.help))
        application.add_handler(CommandHandler("quick", self.quick))
        application.add_handler(CommandHandler("deep", self.deep))
        application.add_handler(CommandHandler("weekly", self.weekly))
        application.add_handler(CommandHandler("weekly_report", self.weekly_report))
        application.add_handler(CommandHandler("mirror", self.mirror))
        application.add_handler(CommandHandler("parliament", self.parliament))
        application.add_handler(CommandHandler("loops", self.loops))
        application.add_handler(CommandHandler("recall", self.recall))
        application.add_handler(CommandHandler("export_recent", self.export_recent))
        application.add_handler(CommandHandler("lens", self.lens))
        application.add_handler(CommandHandler("thinker", self.thinker))
        application.add_handler(CommandHandler("reset", self.reset))
        application.add_handler(CommandHandler("save", self.save))
        application.add_handler(CommandHandler("cancel", self.cancel))
        application.add_handler(CommandHandler("status", self.status))
        application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, self.handle_text))
        application.add_handler(MessageHandler(filters.VOICE, self.handle_voice))

    async def authorize(self, update: Update) -> int | None:
        """Reject or ignore unauthorized users according to configuration."""

        user_id = get_effective_user_id(update)
        decision = evaluate_user_access(user_id=user_id, settings=self.settings)
        if decision.is_authorized:
            return user_id

        if decision.should_reject and update.effective_message is not None:
            await update.effective_message.reply_text("Dieser Bot ist privat.")

        if user_id is not None:
            logger.warning("Rejected unauthorized Telegram user %s", user_id)
        return None

    async def start(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Introduce Denkraum and its interaction model."""

        if await self.authorize(update) is None:
            return
        language = self._command_language(None)
        await update.effective_message.reply_text(start_text(language))

    async def help(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Explain commands, modes, and available lenses."""

        if await self.authorize(update) is None:
            return
        language = self._command_language(None)
        await update.effective_message.reply_text(command_help_text(language))

    async def set_mode(
        self,
        update: Update,
        mode: ConversationMode,
    ) -> None:
        """Activate a new conversation mode for the authorized user."""

        user_id = await self.authorize(update)
        if user_id is None:
            return
        language = self._session_language(user_id, None)
        current_session = self.sessions.get(user_id)
        lens = current_session.lens if current_session is not None else DEFAULT_LENS
        response = self.sessions.set_mode(
            user_id=user_id,
            mode=mode,
            lens=lens,
            preferred_language=language,
        )
        await update.effective_message.reply_text(response.render_text)

    async def quick(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Switch the session into quick mode."""

        await self.set_mode(update=update, mode=ConversationMode.QUICK)

    async def deep(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Switch the session into deep mode."""

        await self.set_mode(update=update, mode=ConversationMode.DEEP)

    async def weekly(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Switch the session into weekly review mode."""

        await self.set_mode(update=update, mode=ConversationMode.WEEKLY)

    async def lens(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Show or update the active philosophical lens."""

        user_id = await self.authorize(update)
        if user_id is None:
            return
        language = self._session_language(user_id, None)

        requested_lens = normalize_lens(" ".join(context.args) if context.args else None)
        if requested_lens is None and context.args:
            await update.effective_message.reply_text(
                (
                    f"Unbekannte Linse. Verfugbar: {format_lens_options()}"
                    if language is SupportedLanguage.DE
                    else f"Unknown lens. Available: {format_lens_options()}"
                )
            )
            return

        if requested_lens is None:
            current = self.sessions.get(user_id)
            current_lens = current.lens.value if current is not None else DEFAULT_LENS.value
            await update.effective_message.reply_text(
                (
                    f"Aktuelle Linse: {current_lens}\nVerfugbar: {format_lens_options()}"
                    if language is SupportedLanguage.DE
                    else f"Current lens: {current_lens}\nAvailable: {format_lens_options()}"
                )
            )
            return

        response = self.sessions.set_lens(
            user_id=user_id,
            lens=PhilosophicalLens.from_value(requested_lens),
            mode=ConversationMode.from_value(self.settings.default_conversation_mode),
            preferred_language=language,
        )
        await update.effective_message.reply_text(
            f"{response.render_text}\n\n{lens_description(response.session.lens, language)}"
        )

    async def thinker(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Show or update the explicit thinker overlay."""

        user_id = await self.authorize(update)
        if user_id is None:
            return
        language = self._session_language(user_id, None)
        requested = normalize_thinker(" ".join(context.args) if context.args else None)
        if requested is None and context.args:
            await update.effective_message.reply_text(
                (
                    f"Unbekannter Denker. Verfugbar: {format_thinker_options()}"
                    if language is SupportedLanguage.DE
                    else f"Unknown thinker. Available: {format_thinker_options()}"
                )
            )
            return
        if requested is None:
            current = self.sessions.get(user_id)
            current_thinker = current.thinker if current is not None else None
            prefix = (
                f"Aktueller Denker: {current_thinker or 'keiner'}"
                if language is SupportedLanguage.DE
                else f"Current thinker: {current_thinker or 'none'}"
            )
            await update.effective_message.reply_text(f"{prefix}\n{thinker_help_text(language)}")
            return
        response = self.sessions.set_thinker(
            user_id=user_id,
            thinker=None if requested == "none" else requested,
            mode=ConversationMode.from_value(self.settings.default_conversation_mode),
            preferred_language=language,
        )
        profile = thinker_profile(response.session.thinker) if response.session is not None else None
        suffix = ""
        if profile is not None:
            suffix = (
                f"\n\nExpliziter Blick: {profile.display_name} -> {profile.lens.value}"
                if language is SupportedLanguage.DE
                else f"\n\nExplicit angle: {profile.display_name} -> {profile.lens.value}"
            )
        await update.effective_message.reply_text(f"{response.render_text}{suffix}")

    async def mirror(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Generate the Dialectical Mirror for the current session or latest saved entry."""

        user_id = await self.authorize(update)
        if user_id is None:
            return
        language = self._session_language(user_id, None)

        session = self.sessions.get(user_id)
        if self.sessions.can_generate_mirror(user_id):
            result = await self.mirror_service.generate_for_session(session)
            await update.effective_message.reply_text(result.text if language is SupportedLanguage.EN else result.text.replace("Dialectical Mirror", "Dialektischer Spiegel").replace("Relevant memory", "Relevante Erinnerung").replace("Compressed truth", "Verdichtete Wahrheit").replace("72-hour self", "72-Stunden-Selbst"))
            return

        entry = self.sessions.latest_saved_entry(user_id)
        if entry is not None:
            result = await self.mirror_service.generate_for_entry(entry)
            await update.effective_message.reply_text(result.text if language is SupportedLanguage.EN else result.text.replace("Dialectical Mirror", "Dialektischer Spiegel").replace("Relevant memory", "Relevante Erinnerung").replace("Compressed truth", "Verdichtete Wahrheit").replace("72-hour self", "72-Stunden-Selbst"))
            return

        await update.effective_message.reply_text(
            (
                "Dafur ist noch nicht genug Material da. Gib mehr Kontext oder speichere zuerst einen Eintrag."
                if language is SupportedLanguage.DE
                else "There is not enough material for a mirror yet. Add more detail or save an entry first."
            )
        )

    async def reset(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Clear the current session state."""

        user_id = await self.authorize(update)
        if user_id is None:
            return
        language = self._session_language(user_id, None)
        response = self.sessions.reset_session(user_id)
        await update.effective_message.reply_text(response.render_text)

    async def parliament(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Surface the current internal parliament from session or latest saved entry."""

        user_id = await self.authorize(update)
        if user_id is None:
            return
        language = self._session_language(user_id, None)

        session = self.sessions.get(user_id)
        if can_generate_parliament_from_session(session):
            result = await self.parliament_service.generate_for_session(session)
            await update.effective_message.reply_text(result.render_text(language=language))
            return

        entry = self.sessions.latest_saved_entry(user_id)
        if entry is not None:
            result = await self.parliament_service.generate_for_entry(entry)
            await update.effective_message.reply_text(result.render_text(language=language))
            return

        await update.effective_message.reply_text(
            (
                "Das Material ist noch zu dunn fur das interne Parlament. Gib mehr Kontext oder speichere zuerst einen Eintrag."
                if language is SupportedLanguage.DE
                else "There is not enough material for parliament yet. Add more detail or save an entry first."
            )
        )

    async def loops(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Show recent meaningful recurring loop patterns when enough entries exist."""

        user_id = await self.authorize(update)
        if user_id is None:
            return
        language = self._session_language(user_id, None)

        result = await self.loop_detector_service.detect_for_user(user_id=user_id)
        await update.effective_message.reply_text(result.render_text(language=language))

    async def recall(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Surface the single most relevant earlier memory for the current theme."""

        user_id = await self.authorize(update)
        if user_id is None:
            return
        language = self._session_language(user_id, None)

        session = self.sessions.get(user_id)
        if session is not None and session.message_count > 0:
            result = self.memory_recall_service.apply_top_memory_to_session(session)
            await update.effective_message.reply_text(result.render_top_card(language=language))
            return

        recent = self.sessions.latest_saved_entry(user_id)
        if recent is not None:
            result = self.memory_recall_service.recall_for_theme(
                user_id=user_id,
                query_text=recent.summary or recent.hidden_thesis or recent.body,
                mode=recent.mode,
                lens=recent.lens,
                limit=1,
                exclude_entry_id=recent.entry_id,
            )
            await update.effective_message.reply_text(result.render_top_card(language=language))
            return

        await update.effective_message.reply_text(
            (
                "Es gibt noch nicht genug Material fur Recall. Speichere erst ein paar Eintrage."
                if language is SupportedLanguage.DE
                else "There is not enough material to recall from yet. Save a few entries first."
            )
        )

    async def weekly_report(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Generate a compact weekly meta-insight for the active weekly session."""

        user_id = await self.authorize(update)
        if user_id is None:
            return
        language = self._session_language(user_id, None)

        session = self.sessions.get(user_id)
        if session is None or session.mode is not ConversationMode.WEEKLY:
            await update.effective_message.reply_text(
                (
                    "Starte /weekly und gib etwas Material, bevor du nach einem Wochenbericht fragst."
                    if language is SupportedLanguage.DE
                    else "Start /weekly and add some material before asking for a weekly report."
                )
            )
            return

        result = await self.weekly_insight_service.generate_for_session(session)
        await update.effective_message.reply_text(result.text)

    async def export_recent(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Export recent saved entries to Markdown and send the file back."""

        user_id = await self.authorize(update)
        if user_id is None:
            return
        language = self._session_language(user_id, None)

        limit = 5
        if context.args:
            try:
                limit = max(1, min(20, int(context.args[0])))
            except ValueError:
                await update.effective_message.reply_text(
                    "Nutze /export_recent oder /export_recent 5."
                    if language is SupportedLanguage.DE
                    else "Use /export_recent or /export_recent 5."
                )
                return

        entries = self.memory_store.fetch_recent_entries(user_id=user_id, limit=limit)
        if not entries:
            await update.effective_message.reply_text(
                "Es gibt noch keine gespeicherten Eintrage zum Export."
                if language is SupportedLanguage.DE
                else "There are no saved entries to export yet."
            )
            return

        export_path = export_recent_entries_markdown(
            entries=entries,
            output_dir=self.settings.export_dir,
            title="Denkraum Recent Export",
        )
        logger.info("Exported %s entries to %s", len(entries), export_path)
        message = update.effective_message
        if message is None:
            return
        with export_path.open("rb") as handle:
            await message.reply_document(
                document=InputFile(handle, filename=export_path.name),
                caption=(
                    f"{len(entries)} letzte Eintrag{'e' if len(entries) != 1 else ''} exportiert."
                    if language is SupportedLanguage.DE
                    else f"Exported {len(entries)} recent entr{'y' if len(entries) == 1 else 'ies'}."
                ),
            )

    async def save(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Persist the current session to the SQLite memory store."""

        user_id = await self.authorize(update)
        if user_id is None:
            return

        session = self.sessions.get(user_id)
        if session is not None and should_attempt_hidden_thesis(session):
            await self.hidden_thesis_service.detect_for_session(session)
        if session is not None and session.mode is ConversationMode.WEEKLY:
            await self.weekly_insight_service.generate_for_session(session)

        response = self.sessions.save_session(user_id)
        await update.effective_message.reply_text(response.render_text)

    async def cancel(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Abort the current reflective session."""

        user_id = await self.authorize(update)
        if user_id is None:
            return
        response = self.sessions.cancel_session(user_id)
        await update.effective_message.reply_text(response.render_text)

    async def status(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Report the current session mode, lens, and activity state."""

        user_id = await self.authorize(update)
        if user_id is None:
            return
        language = self._session_language(user_id, None)
        response = self.sessions.inspect_session(user_id)
        await update.effective_message.reply_text(
            f"{response.render_text}\n\n{self._runtime_status_text(user_id, language)}"
        )

    async def handle_text(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Capture incoming text and advance the conversation lifecycle."""

        user_id = await self.authorize(update)
        if user_id is None:
            return

        message = update.effective_message
        if message is None or message.text is None:
            return
        language = self._session_language(user_id, message.text)
        if self.settings.enable_meta_router:
            meta = route_meta_message(
                text=message.text,
                language=language,
                session=self.sessions.get(user_id),
                provider=self.llm_adapter.provider_name,
                model=self.llm_adapter.model,
            )
            if meta is not None:
                await message.reply_text(meta.text)
                return

        prior_hidden_thesis = None
        prior_relevant_memory = None
        prior_weekly_summary = None
        current = self.sessions.get(user_id)
        if current is not None and current.reflection_draft is not None:
            prior_hidden_thesis = current.reflection_draft.hidden_thesis
            prior_relevant_memory = current.reflection_draft.relevant_memory_note
            prior_weekly_summary = current.reflection_draft.summary

        rendered = await self._process_text_input(
            user_id=user_id,
            text=message.text,
            language=language,
            prior_hidden_thesis=prior_hidden_thesis,
            prior_relevant_memory=prior_relevant_memory,
            prior_weekly_summary=prior_weekly_summary,
        )
        await message.reply_text(rendered)

    async def handle_voice(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Download, transcribe, and route Telegram voice messages into the text flow."""

        user_id = await self.authorize(update)
        if user_id is None:
            return

        message = update.effective_message
        voice = message.voice if message is not None else None
        if message is None or voice is None:
            return

        audio_path = self._voice_path(user_id=user_id, file_id=voice.file_id)
        try:
            telegram_file = await context.bot.get_file(voice.file_id)
            await telegram_file.download_to_drive(custom_path=audio_path)
        except Exception as exc:  # pragma: no cover - network/runtime boundary
            logger.exception("Failed to download voice message %s", voice.file_id)
            await message.reply_text(f"Voice download failed: {exc}")
            return

        self.transcription_manager.provider = self.transcription_provider
        result = await self.transcription_manager.transcribe(audio_path)
        if not result.ok or not result.text:
            logger.info(
                "Voice transcription unavailable for %s via %s: %s",
                audio_path.name,
                result.provider,
                result.error,
            )
            await message.reply_text(result.error or "Voice transcription failed.")
            return

        logger.info(
            "Transcribed voice message %s via %s in %.3fs",
            audio_path.name,
            result.provider,
            result.latency_seconds,
        )
        await message.reply_text(f"Transcribed voice note via {result.provider}.")
        language = self._session_language(user_id, result.text)

        prior_hidden_thesis = None
        prior_relevant_memory = None
        prior_weekly_summary = None
        current = self.sessions.get(user_id)
        if current is not None and current.reflection_draft is not None:
            prior_hidden_thesis = current.reflection_draft.hidden_thesis
            prior_relevant_memory = current.reflection_draft.relevant_memory_note
            prior_weekly_summary = current.reflection_draft.summary

        rendered = await self._process_text_input(
            user_id=user_id,
            text=result.text,
            language=language,
            prior_hidden_thesis=prior_hidden_thesis,
            prior_relevant_memory=prior_relevant_memory,
            prior_weekly_summary=prior_weekly_summary,
        )
        await message.reply_text(rendered)

    async def _process_text_input(
        self,
        *,
        user_id: int,
        text: str,
        language: SupportedLanguage,
        prior_hidden_thesis: str | None,
        prior_relevant_memory: str | None,
        prior_weekly_summary: str | None,
    ) -> str:
        """Run the shared session/intelligence pipeline for text or transcribed voice."""

        from denkraum.conversation.models import SessionState
        from denkraum.conversation.prompts import build_conversational_llm_request

        response = self.sessions.handle_user_message(
            user_id=user_id,
            text=text,
            preferred_language=language,
        )
        session = response.session

        conversational_states = {
            SessionState.CAPTURING,
            SessionState.CLARIFYING,
            SessionState.REFLECTING,
            SessionState.READY_TO_SAVE,
        }
        if session is not None and session.state in conversational_states:
            llm_response = await self.llm_adapter.generate(
                build_conversational_llm_request(session=session)
            )
            if llm_response.ok:
                rendered = llm_response.text
            else:
                rendered = response.render_text
                model_hint = (
                    f"Modellantwort fehlt gerade ({self.llm_adapter.provider_name}/{self.llm_adapter.model}): {llm_response.error}"
                    if language is SupportedLanguage.DE
                    else f"Model reply is unavailable right now ({self.llm_adapter.provider_name}/{self.llm_adapter.model}): {llm_response.error}"
                )
                rendered = f"{rendered}\n\n{model_hint}"
            if session.state is SessionState.READY_TO_SAVE:
                save_hint = (
                    "Bereit zum Speichern — nutze /save."
                    if language is SupportedLanguage.DE
                    else "Ready to save — use /save."
                )
                rendered = f"{rendered}\n\n{save_hint}"
        else:
            rendered = response.render_text

        if session is not None and should_attempt_hidden_thesis(session):
            thesis_result = await self.hidden_thesis_service.detect_for_session(session)
            if thesis_result.should_surface and thesis_result.thesis != prior_hidden_thesis:
                rendered = f"{rendered}\n\n{thesis_result.render_text(language=language)}"
        if session is not None and session.mode is ConversationMode.DEEP and session.message_count >= 2:
            recall_result = self.memory_recall_service.apply_top_memory_to_session(session)
            top_note = recall_result.top_candidate.short_note() if recall_result.top_candidate else None
            if (
                top_note is not None
                and top_note != prior_relevant_memory
                and self._is_meaningful_memory(top_note)
            ):
                rendered = f"{rendered}\n\n{recall_result.render_top_card(language=language)}"
        if session is not None and session.mode is ConversationMode.WEEKLY and session.message_count >= 2:
            weekly_result = await self.weekly_insight_service.generate_for_session(session)
            current_summary = (
                session.reflection_draft.summary
                if session.reflection_draft is not None
                else None
            )
            if current_summary != prior_weekly_summary:
                rendered = f"{rendered}\n\n{weekly_result.text}"
        return rendered

    @staticmethod
    def _is_meaningful_memory(note: str | None) -> bool:
        """Return True only if a memory note contains real insight content."""

        if not note:
            return False
        lower = note.lower()
        if "captured message" in lower or "reflection with" in lower:
            return False
        if lower.startswith("draft placeholder"):
            return False
        return True

    def _voice_path(self, *, user_id: int, file_id: str) -> Path:
        """Return the local storage path for a downloaded Telegram voice file."""

        return self.settings.voice_storage_dir / f"{user_id}-{file_id}.ogg"

    def _command_language(self, text: str | None) -> SupportedLanguage:
        return choose_reply_language(
            preferred=normalize_language(self.settings.default_language),
            latest_text=text,
            default=normalize_language(self.settings.default_language),
        )

    def _session_language(self, user_id: int, text: str | None) -> SupportedLanguage:
        session = self.sessions.get(user_id)
        return choose_reply_language(
            preferred=session.preferred_language if session is not None else self._command_language(None),
            latest_text=text,
            default=self._command_language(None),
        )

    def _runtime_status_text(self, user_id: int, language: SupportedLanguage) -> str:
        session = self.sessions.get(user_id)
        if language is SupportedLanguage.DE:
            return "\n".join(
                [
                    "Runtime",
                    f"Dialog-Provider: {self.llm_adapter.provider_name}",
                    f"Dialog-Modell: {self.llm_adapter.model}",
                    f"Weekly-Provider: {self.weekly_adapter.provider_name}",
                    f"Weekly-Modell: {self.weekly_adapter.model}",
                    f"Sprache: {(session.preferred_language.value if session else language.value)}",
                    f"Denker: {(session.thinker or 'keiner') if session else 'keiner'}",
                ]
            )
        return "\n".join(
            [
                "Runtime",
                f"Conversation provider: {self.llm_adapter.provider_name}",
                f"Conversation model: {self.llm_adapter.model}",
                f"Weekly provider: {self.weekly_adapter.provider_name}",
                f"Weekly model: {self.weekly_adapter.model}",
                f"Language: {(session.preferred_language.value if session else language.value)}",
                f"Thinker: {(session.thinker or 'none') if session else 'none'}",
            ]
        )
