from __future__ import annotations

import importlib
from pathlib import Path


def load_config_module():
    module = importlib.import_module("denkraum.config")
    module.get_settings.cache_clear()
    return importlib.reload(module)


def test_settings_load_from_environment(monkeypatch, tmp_path: Path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DENKRAUM_ENVIRONMENT", "test")
    monkeypatch.setenv("DENKRAUM_LOG_LEVEL", "DEBUG")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "token-123")
    monkeypatch.setenv("TELEGRAM_ALLOWED_USER_ID", "10")
    monkeypatch.setenv("TELEGRAM_REJECT_UNAUTHORIZED", "true")
    monkeypatch.setenv("DENKRAUM_DATABASE_PATH", str(tmp_path / "denkraum.db"))
    monkeypatch.setenv("DENKRAUM_EXPORT_DIR", str(tmp_path / "exports"))
    monkeypatch.setenv("DENKRAUM_MEMORY_RECALL_LIMIT", "12")
    monkeypatch.setenv("DENKRAUM_LLM_PROVIDER", "glm")
    monkeypatch.setenv("DENKRAUM_LLM_MODEL", "glm-4")
    monkeypatch.setenv("DENKRAUM_LLM_TIMEOUT_SECONDS", "45")
    monkeypatch.setenv("GLM_API_KEY", "glm-key")
    monkeypatch.setenv("GLM_BASE_URL", "https://glm.example")
    monkeypatch.setenv("KIMI_API_KEY", "kimi-key")
    monkeypatch.setenv("KIMI_BASE_URL", "https://kimi.example")
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://api.openai.example/v1")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://localhost:11434")
    monkeypatch.setenv("OLLAMA_MODEL", "llama-test")
    monkeypatch.setenv("DENKRAUM_TRANSCRIPTION_PROVIDER", "faster_whisper")
    monkeypatch.setenv("DENKRAUM_TRANSCRIPTION_MODEL", "small")
    monkeypatch.setenv("DENKRAUM_VOICE_STORAGE_DIR", str(tmp_path / "voice"))

    config = load_config_module()
    settings = config.get_settings()

    assert settings.environment == "test"
    assert settings.log_level == "DEBUG"
    assert settings.telegram_bot_token == "token-123"
    assert settings.telegram_allowed_user_id == 10
    assert settings.telegram_reject_unauthorized is True
    assert settings.authorized_user_ids == (10,)
    assert settings.database_path == tmp_path / "denkraum.db"
    assert settings.export_dir == tmp_path / "exports"
    assert settings.memory_recall_limit == 12
    assert settings.llm_provider == "glm"
    assert settings.llm_model == "glm-4"
    assert settings.llm_timeout_seconds == 45.0
    assert settings.glm_api_key == "glm-key"
    assert settings.glm_base_url == "https://glm.example"
    assert settings.kimi_api_key == "kimi-key"
    assert settings.kimi_base_url == "https://kimi.example"
    assert settings.openai_api_key == "openai-key"
    assert settings.openai_base_url == "https://api.openai.example/v1"
    assert settings.ollama_base_url == "http://localhost:11434"
    assert settings.ollama_model == "llama-test"
    assert settings.transcription_provider == "faster_whisper"
    assert settings.transcription_model == "small"
    assert settings.voice_storage_dir == tmp_path / "voice"


def test_missing_bot_configuration_reports_required_values(monkeypatch, tmp_path: Path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_ALLOWED_USER_ID", raising=False)

    config = load_config_module()
    settings = config.get_settings()

    assert settings.missing_bot_configuration() == [
        "TELEGRAM_BOT_TOKEN",
        "TELEGRAM_ALLOWED_USER_ID",
    ]


def test_default_llm_settings_are_ollama_first(monkeypatch, tmp_path: Path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DENKRAUM_LLM_PROVIDER", raising=False)
    monkeypatch.delenv("DENKRAUM_LLM_MODEL", raising=False)
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)

    config = load_config_module()
    settings = config.get_settings()

    assert settings.llm_provider == "ollama"
    assert settings.llm_model == "qwen3.5:27b"
    assert settings.ollama_model == "qwen3.5:27b"
    assert settings.safe_summary()["ollama_model"] == "qwen3.5:27b"


def test_runtime_directories_are_created(monkeypatch, tmp_path: Path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DENKRAUM_DATABASE_PATH", str(tmp_path / "data" / "denkraum.db"))
    monkeypatch.setenv("DENKRAUM_EXPORT_DIR", str(tmp_path / "exports"))
    monkeypatch.setenv("DENKRAUM_VOICE_STORAGE_DIR", str(tmp_path / "voice"))

    config = load_config_module()
    settings = config.get_settings()
    settings.prepare_runtime_dirs()

    assert settings.database_path.parent.exists()
    assert settings.export_dir.exists()
    assert settings.voice_storage_dir.exists()
