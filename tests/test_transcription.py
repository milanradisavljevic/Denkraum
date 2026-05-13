from __future__ import annotations

from pathlib import Path

import pytest

from denkraum.config import Settings
from denkraum.voice.transcription import (
    BaseTranscriptionProvider,
    FasterWhisperTranscriptionProvider,
    NoOpTranscriptionProvider,
    TranscriptionManager,
    TranscriptionResult,
    create_transcription_provider,
)


@pytest.mark.asyncio
async def test_noop_transcription_provider_fails_gracefully(tmp_path: Path):
    provider = NoOpTranscriptionProvider(model_name="disabled")

    result = await provider.transcribe(tmp_path / "sample.ogg")

    assert result.ok is False
    assert result.error is not None
    assert "Voice transcription is not available" in result.error


@pytest.mark.asyncio
async def test_faster_whisper_provider_reports_missing_dependency(tmp_path: Path, monkeypatch):
    provider = FasterWhisperTranscriptionProvider(model_name="small")
    monkeypatch.setattr(provider, "_transcribe_sync", lambda audio_path: (_ for _ in ()).throw(ImportError()))

    result = await provider.transcribe(tmp_path / "sample.ogg")

    assert result.ok is False
    assert result.error is not None


def test_transcription_factory_selects_provider():
    settings = Settings(
        transcription_enabled=True,
        transcription_provider="faster_whisper",
        transcription_model="small",
    )

    provider = create_transcription_provider(settings)

    assert isinstance(provider, FasterWhisperTranscriptionProvider)


class RecordingProvider(BaseTranscriptionProvider):
    def __init__(self) -> None:
        super().__init__(provider_name="recording", model_name="test-model")
        self.paths: list[Path] = []

    async def transcribe(self, audio_path: Path) -> TranscriptionResult:
        self.paths.append(audio_path)
        return TranscriptionResult(
            ok=True,
            text="transcribed",
            provider=self.provider_name,
            model=self.model_name,
            latency_seconds=0.0,
            raw_payload={"path_exists_during_call": audio_path.exists()},
        )


@pytest.mark.asyncio
async def test_transcription_manager_transcribe_bytes_cleans_up_temp_file(tmp_path: Path):
    provider = RecordingProvider()
    manager = TranscriptionManager(provider=provider, temp_dir=tmp_path)

    result = await manager.transcribe_bytes(b"voice-bytes", file_stem="sample")

    assert result.ok is True
    assert provider.paths
    assert result.raw_payload == {"path_exists_during_call": True}
    assert provider.paths[0].parent == tmp_path
    assert provider.paths[0].exists() is False


@pytest.mark.asyncio
async def test_transcription_manager_reports_missing_file(tmp_path: Path):
    manager = TranscriptionManager(provider=RecordingProvider(), temp_dir=tmp_path)

    result = await manager.transcribe(tmp_path / "missing.ogg")

    assert result.ok is False
    assert "Audio file not found" in (result.error or "")
