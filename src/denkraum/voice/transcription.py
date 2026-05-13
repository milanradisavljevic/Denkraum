"""Voice transcription providers and result models."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path
import tempfile
import time
from typing import Any


@dataclass(frozen=True, slots=True)
class TranscriptionResult:
    """Normalized result from a transcription provider."""

    ok: bool
    text: str | None
    provider: str
    model: str
    latency_seconds: float
    error: str | None = None
    raw_payload: dict[str, Any] | None = None


class BaseTranscriptionProvider:
    """Common async interface for speech-to-text providers."""

    provider_name: str
    model_name: str

    def __init__(self, *, provider_name: str, model_name: str) -> None:
        self.provider_name = provider_name
        self.model_name = model_name

    async def transcribe(self, audio_path: Path) -> TranscriptionResult:
        """Transcribe a local audio file."""

        raise NotImplementedError

    async def is_available(self) -> bool:
        """Report whether this provider is operational in the current runtime."""

        return True


class NoOpTranscriptionProvider(BaseTranscriptionProvider):
    """Graceful fallback provider used when transcription is unavailable."""

    def __init__(self, *, model_name: str = "disabled") -> None:
        super().__init__(provider_name="noop", model_name=model_name)

    async def transcribe(self, audio_path: Path) -> TranscriptionResult:
        started = time.perf_counter()
        latency = time.perf_counter() - started
        return TranscriptionResult(
            ok=False,
            text=None,
            provider=self.provider_name,
            model=self.model_name,
            latency_seconds=latency,
            error=(
                "Voice transcription is not available in this runtime. "
                "Enable it with DENKRAUM_TRANSCRIPTION_ENABLED=true and a supported provider."
            ),
            raw_payload={"audio_path": str(audio_path)},
        )

    async def is_available(self) -> bool:
        """The no-op provider is intentionally unavailable for real transcription."""

        return False


class FasterWhisperTranscriptionProvider(BaseTranscriptionProvider):
    """Optional local faster-whisper based transcription provider."""

    def __init__(self, *, model_name: str = "small") -> None:
        super().__init__(provider_name="faster_whisper", model_name=model_name)

    async def transcribe(self, audio_path: Path) -> TranscriptionResult:
        started = time.perf_counter()
        try:
            text, info = await asyncio.to_thread(self._transcribe_sync, audio_path)
        except ImportError:
            return TranscriptionResult(
                ok=False,
                text=None,
                provider=self.provider_name,
                model=self.model_name,
                latency_seconds=time.perf_counter() - started,
                error=(
                    "faster-whisper is not installed. Install the optional voice dependency to use local transcription."
                ),
            )
        except Exception as exc:  # pragma: no cover - defensive runtime guard
            return TranscriptionResult(
                ok=False,
                text=None,
                provider=self.provider_name,
                model=self.model_name,
                latency_seconds=time.perf_counter() - started,
                error=f"Voice transcription failed: {exc}",
            )

        cleaned = " ".join(text.split()).strip()
        if not cleaned:
            return TranscriptionResult(
                ok=False,
                text=None,
                provider=self.provider_name,
                model=self.model_name,
                latency_seconds=time.perf_counter() - started,
                error="The voice message could not be transcribed into usable text.",
                raw_payload={"info": info},
            )
        return TranscriptionResult(
            ok=True,
            text=cleaned,
            provider=self.provider_name,
            model=self.model_name,
            latency_seconds=time.perf_counter() - started,
            raw_payload={"info": info},
        )

    def _transcribe_sync(self, audio_path: Path) -> tuple[str, dict[str, Any]]:
        from faster_whisper import WhisperModel  # type: ignore[import-not-found]

        model = WhisperModel(self.model_name, device="auto", compute_type="int8")
        segments, info = model.transcribe(str(audio_path))
        text = " ".join(segment.text.strip() for segment in segments if segment.text.strip())
        return text, {
            "language": getattr(info, "language", None),
            "duration": getattr(info, "duration", None),
        }

    async def is_available(self) -> bool:
        """Check whether the optional local transcription dependency is installed."""

        try:
            await asyncio.to_thread(__import__, "faster_whisper")
        except ImportError:
            return False
        return True


@dataclass(slots=True)
class TranscriptionManager:
    """Small orchestration layer around a configured transcription provider."""

    provider: BaseTranscriptionProvider
    temp_dir: Path | None = None

    @property
    def provider_name(self) -> str:
        """Expose the active provider name for logging and UX."""

        return self.provider.provider_name

    async def is_available(self) -> bool:
        """Check whether the configured provider can transcribe in this runtime."""

        return await self.provider.is_available()

    async def transcribe(self, audio_path: Path) -> TranscriptionResult:
        """Transcribe a local file with a small existence guard."""

        if not audio_path.exists():
            return TranscriptionResult(
                ok=False,
                text=None,
                provider=self.provider.provider_name,
                model=self.provider.model_name,
                latency_seconds=0.0,
                error=f"Audio file not found: {audio_path}",
            )
        return await self.provider.transcribe(audio_path)

    async def transcribe_bytes(
        self,
        audio_data: bytes,
        *,
        suffix: str = ".ogg",
        file_stem: str = "voice",
    ) -> TranscriptionResult:
        """Write raw audio bytes to a temp file, transcribe them, then clean up."""

        if self.temp_dir is not None:
            self.temp_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            prefix=f"{file_stem}-",
            suffix=suffix,
            dir=self.temp_dir,
            delete=False,
        ) as handle:
            handle.write(audio_data)
            audio_path = Path(handle.name)

        try:
            return await self.transcribe(audio_path)
        finally:
            audio_path.unlink(missing_ok=True)


def create_transcription_provider(settings: Any) -> BaseTranscriptionProvider:
    """Create the configured transcription provider with graceful fallback."""

    enabled = bool(getattr(settings, "transcription_enabled", False))
    provider = str(getattr(settings, "transcription_provider", "noop")).strip().lower()
    model_name = str(getattr(settings, "transcription_model", "whisper-small"))

    if not enabled:
        return NoOpTranscriptionProvider(model_name=model_name)
    if provider in {"noop", "none"}:
        return NoOpTranscriptionProvider(model_name=model_name)
    if provider in {"faster_whisper", "faster-whisper"}:
        return FasterWhisperTranscriptionProvider(model_name=model_name)
    return NoOpTranscriptionProvider(model_name=model_name)


def create_transcription_manager(settings: Any) -> TranscriptionManager:
    """Create a transcription manager around the configured provider."""

    return TranscriptionManager(
        provider=create_transcription_provider(settings),
        temp_dir=getattr(settings, "voice_storage_dir", None),
    )
