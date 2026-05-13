"""Environment-driven runtime configuration for Denkraum."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import os
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATABASE_PATH = PROJECT_ROOT / "data" / "denkraum.db"
DEFAULT_EXPORT_DIR = PROJECT_ROOT / "exports"
DEFAULT_VOICE_STORAGE_DIR = PROJECT_ROOT / "data" / "voice"

try:
    from pydantic import AliasChoices, Field
    from pydantic_settings import BaseSettings, SettingsConfigDict

    _PYDANTIC_SETTINGS_AVAILABLE = True
except ImportError:
    BaseSettings = object  # type: ignore[assignment]
    AliasChoices = None  # type: ignore[assignment]
    Field = None  # type: ignore[assignment]
    SettingsConfigDict = dict  # type: ignore[assignment]
    _PYDANTIC_SETTINGS_AVAILABLE = False


def _as_bool(value: str | bool | None, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _as_int(value: str | int | None, default: int) -> int:
    if value is None or value == "":
        return default
    if isinstance(value, int):
        return value
    return int(value)


def _as_float(value: str | float | None, default: float) -> float:
    if value is None or value == "":
        return default
    if isinstance(value, float):
        return value
    return float(value)


def _as_path(value: str | Path | None, default: Path) -> Path:
    if value is None or value == "":
        return default
    path = value if isinstance(value, Path) else Path(value)
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def _as_optional_int(value: str | int | None) -> int | None:
    if value is None or value == "":
        return None
    if isinstance(value, int):
        return value
    return int(value)


if _PYDANTIC_SETTINGS_AVAILABLE:

    class Settings(BaseSettings):
        """Validated runtime settings loaded from environment variables."""

        model_config = SettingsConfigDict(
            env_prefix="DENKRAUM_",
            env_file=".env",
            env_file_encoding="utf-8",
            case_sensitive=False,
            extra="ignore",
            populate_by_name=True,
        )

        environment: str = "development"
        log_level: str = "INFO"
        timezone: str = "Europe/Berlin"
        telegram_bot_token: str | None = Field(
            default=None,
            validation_alias=AliasChoices("TELEGRAM_BOT_TOKEN", "DENKRAUM_TELEGRAM_BOT_TOKEN"),
        )
        telegram_allowed_user_id: int | None = Field(
            default=None,
            validation_alias=AliasChoices(
                "TELEGRAM_ALLOWED_USER_ID",
                "DENKRAUM_TELEGRAM_ALLOWED_USER_ID",
            ),
        )
        telegram_reject_unauthorized: bool = Field(
            default=False,
            validation_alias=AliasChoices(
                "TELEGRAM_REJECT_UNAUTHORIZED",
                "DENKRAUM_TELEGRAM_REJECT_UNAUTHORIZED",
            ),
        )
        telegram_poll_interval_seconds: float = 1.0
        default_conversation_mode: str = "deep"
        default_language: str = "de"
        enable_meta_router: bool = True
        database_path: Path = Field(default=DEFAULT_DATABASE_PATH)
        export_dir: Path = Field(default=DEFAULT_EXPORT_DIR)
        llm_provider: str = "ollama"
        llm_model: str = "qwen3.5:27b"
        llm_model_deep: str = Field(
            default="gpt-4o",
            validation_alias=AliasChoices("DENKRAUM_LLM_MODEL_DEEP", "LLM_MODEL_DEEP"),
        )
        llm_timeout_seconds: float = 30.0
        glm_api_key: str | None = Field(
            default=None,
            validation_alias=AliasChoices("GLM_API_KEY", "DENKRAUM_GLM_API_KEY"),
        )
        glm_base_url: str = Field(
            default="https://open.bigmodel.cn/api/paas/v4",
            validation_alias=AliasChoices("GLM_BASE_URL", "DENKRAUM_GLM_BASE_URL"),
        )
        kimi_api_key: str | None = Field(
            default=None,
            validation_alias=AliasChoices("KIMI_API_KEY", "DENKRAUM_KIMI_API_KEY"),
        )
        kimi_base_url: str = Field(
            default="https://api.moonshot.ai/v1",
            validation_alias=AliasChoices("KIMI_BASE_URL", "DENKRAUM_KIMI_BASE_URL"),
        )
        openai_api_key: str | None = Field(
            default=None,
            validation_alias=AliasChoices(
                "OPENAI_API_KEY",
                "OPEN_AI_API_KEY",
                "DENKRAUM_OPENAI_API_KEY",
            ),
        )
        openai_base_url: str = Field(
            default="https://api.openai.com/v1",
            validation_alias=AliasChoices("OPENAI_BASE_URL", "DENKRAUM_OPENAI_BASE_URL"),
        )
        ollama_base_url: str = Field(
            default="http://localhost:11434",
            validation_alias=AliasChoices("OLLAMA_BASE_URL", "DENKRAUM_OLLAMA_BASE_URL"),
        )
        ollama_model: str = Field(
            default="qwen3.5:27b",
            validation_alias=AliasChoices("OLLAMA_MODEL", "DENKRAUM_OLLAMA_MODEL"),
        )
        request_timeout_seconds: float = 30.0
        memory_recall_limit: int = 8
        transcription_enabled: bool = False
        transcription_provider: str = "noop"
        transcription_model: str = "whisper-small"
        voice_storage_dir: Path = Field(default=DEFAULT_VOICE_STORAGE_DIR)

        @property
        def authorized_user_ids(self) -> tuple[int, ...]:
            if self.telegram_allowed_user_id is None:
                return ()
            return (self.telegram_allowed_user_id,)

        def prepare_runtime_dirs(self) -> None:
            self.database_path.parent.mkdir(parents=True, exist_ok=True)
            self.export_dir.mkdir(parents=True, exist_ok=True)
            self.voice_storage_dir.mkdir(parents=True, exist_ok=True)

        def missing_bot_configuration(self) -> list[str]:
            """Return required Telegram settings that are currently missing."""

            missing = []
            if not self.telegram_bot_token:
                missing.append("TELEGRAM_BOT_TOKEN")
            if self.telegram_allowed_user_id is None:
                missing.append("TELEGRAM_ALLOWED_USER_ID")
            return missing

        def safe_summary(self) -> dict[str, Any]:
            return {
                "environment": self.environment,
                "log_level": self.log_level,
                "timezone": self.timezone,
                "telegram_allowed_user_id": self.telegram_allowed_user_id,
                "telegram_reject_unauthorized": self.telegram_reject_unauthorized,
                "database_path": str(self.database_path),
                "export_dir": str(self.export_dir),
                "llm_provider": self.llm_provider,
                "llm_model": self.llm_model,
                "llm_model_deep": self.llm_model_deep,
                "llm_timeout_seconds": self.llm_timeout_seconds,
                "request_timeout_seconds": self.request_timeout_seconds,
                "memory_recall_limit": self.memory_recall_limit,
                "openai_base_url": self.openai_base_url,
                "ollama_base_url": self.ollama_base_url,
                "ollama_model": self.ollama_model,
                "transcription_enabled": self.transcription_enabled,
                "transcription_provider": self.transcription_provider,
                "transcription_model": self.transcription_model,
                "voice_storage_dir": str(self.voice_storage_dir),
                "default_conversation_mode": self.default_conversation_mode,
                "default_language": self.default_language,
                "enable_meta_router": self.enable_meta_router,
            }


else:

    @dataclass(slots=True)
    class Settings:
        """Fallback settings loader used before optional dependencies are installed."""

        environment: str = "development"
        log_level: str = "INFO"
        timezone: str = "Europe/Berlin"
        telegram_bot_token: str | None = None
        telegram_allowed_user_id: int | None = None
        telegram_reject_unauthorized: bool = False
        telegram_poll_interval_seconds: float = 1.0
        default_conversation_mode: str = "deep"
        default_language: str = "de"
        enable_meta_router: bool = True
        database_path: Path = DEFAULT_DATABASE_PATH
        export_dir: Path = DEFAULT_EXPORT_DIR
        llm_provider: str = "ollama"
        llm_model: str = "qwen3.5:27b"
        llm_model_deep: str = "gpt-4o"
        llm_timeout_seconds: float = 30.0
        glm_api_key: str | None = None
        glm_base_url: str = "https://open.bigmodel.cn/api/paas/v4"
        kimi_api_key: str | None = None
        kimi_base_url: str = "https://api.moonshot.ai/v1"
        openai_api_key: str | None = None
        openai_base_url: str = "https://api.openai.com/v1"
        ollama_base_url: str = "http://localhost:11434"
        ollama_model: str = "qwen3.5:27b"
        request_timeout_seconds: float = 30.0
        memory_recall_limit: int = 8
        transcription_enabled: bool = False
        transcription_provider: str = "noop"
        transcription_model: str = "whisper-small"
        voice_storage_dir: Path = DEFAULT_VOICE_STORAGE_DIR

        @classmethod
        def from_env(cls) -> "Settings":
            env = os.environ
            return cls(
                environment=env.get("DENKRAUM_ENVIRONMENT", "development"),
                log_level=env.get("DENKRAUM_LOG_LEVEL", "INFO"),
                timezone=env.get("DENKRAUM_TIMEZONE", "Europe/Berlin"),
                telegram_bot_token=env.get("TELEGRAM_BOT_TOKEN")
                or env.get("DENKRAUM_TELEGRAM_BOT_TOKEN"),
                telegram_allowed_user_id=_as_optional_int(
                    env.get("TELEGRAM_ALLOWED_USER_ID")
                    or env.get("DENKRAUM_TELEGRAM_ALLOWED_USER_ID")
                ),
                telegram_reject_unauthorized=_as_bool(
                    env.get("TELEGRAM_REJECT_UNAUTHORIZED")
                    or env.get("DENKRAUM_TELEGRAM_REJECT_UNAUTHORIZED"),
                    False,
                ),
                telegram_poll_interval_seconds=_as_float(
                    env.get("DENKRAUM_TELEGRAM_POLL_INTERVAL_SECONDS"),
                    1.0,
                ),
                default_conversation_mode=env.get(
                    "DENKRAUM_DEFAULT_CONVERSATION_MODE",
                    "deep",
                ),
                default_language=env.get("DENKRAUM_DEFAULT_LANGUAGE", "de"),
                enable_meta_router=_as_bool(
                    env.get("DENKRAUM_ENABLE_META_ROUTER"),
                    True,
                ),
                database_path=_as_path(
                    env.get("DENKRAUM_DATABASE_PATH"),
                    DEFAULT_DATABASE_PATH,
                ),
                export_dir=_as_path(
                    env.get("DENKRAUM_EXPORT_DIR"),
                    DEFAULT_EXPORT_DIR,
                ),
                llm_provider=env.get("DENKRAUM_LLM_PROVIDER", "ollama"),
                llm_model=env.get("DENKRAUM_LLM_MODEL", "qwen3.5:27b"),
                llm_model_deep=env.get("DENKRAUM_LLM_MODEL_DEEP") or env.get("LLM_MODEL_DEEP") or "gpt-4o",
                llm_timeout_seconds=_as_float(
                    env.get("DENKRAUM_LLM_TIMEOUT_SECONDS"),
                    30.0,
                ),
                glm_api_key=env.get("GLM_API_KEY") or env.get("DENKRAUM_GLM_API_KEY"),
                glm_base_url=env.get(
                    "GLM_BASE_URL",
                )
                or env.get(
                    "DENKRAUM_GLM_BASE_URL",
                    "https://open.bigmodel.cn/api/paas/v4",
                ),
                kimi_api_key=env.get("KIMI_API_KEY") or env.get("DENKRAUM_KIMI_API_KEY"),
                kimi_base_url=env.get("KIMI_BASE_URL")
                or env.get("DENKRAUM_KIMI_BASE_URL", "https://api.moonshot.ai/v1"),
                openai_api_key=env.get("OPENAI_API_KEY")
                or env.get("OPEN_AI_API_KEY")
                or env.get("DENKRAUM_OPENAI_API_KEY"),
                openai_base_url=env.get("OPENAI_BASE_URL")
                or env.get("DENKRAUM_OPENAI_BASE_URL", "https://api.openai.com/v1"),
                ollama_base_url=env.get("OLLAMA_BASE_URL")
                or env.get("DENKRAUM_OLLAMA_BASE_URL", "http://localhost:11434"),
                ollama_model=env.get("OLLAMA_MODEL") or env.get("DENKRAUM_OLLAMA_MODEL", "qwen3.5:27b"),
                request_timeout_seconds=_as_float(
                    env.get("DENKRAUM_REQUEST_TIMEOUT_SECONDS"),
                    30.0,
                ),
                memory_recall_limit=_as_int(
                    env.get("DENKRAUM_MEMORY_RECALL_LIMIT"),
                    8,
                ),
                transcription_enabled=_as_bool(
                    env.get("DENKRAUM_TRANSCRIPTION_ENABLED"),
                    False,
                ),
                transcription_provider=env.get("DENKRAUM_TRANSCRIPTION_PROVIDER", "noop"),
                transcription_model=env.get("DENKRAUM_TRANSCRIPTION_MODEL", "whisper-small"),
                voice_storage_dir=_as_path(
                    env.get("DENKRAUM_VOICE_STORAGE_DIR"),
                    DEFAULT_VOICE_STORAGE_DIR,
                ),
            )

        @property
        def authorized_user_ids(self) -> tuple[int, ...]:
            if self.telegram_allowed_user_id is None:
                return ()
            return (self.telegram_allowed_user_id,)

        def prepare_runtime_dirs(self) -> None:
            self.database_path.parent.mkdir(parents=True, exist_ok=True)
            self.export_dir.mkdir(parents=True, exist_ok=True)
            self.voice_storage_dir.mkdir(parents=True, exist_ok=True)

        def missing_bot_configuration(self) -> list[str]:
            """Return required Telegram settings that are currently missing."""

            missing = []
            if not self.telegram_bot_token:
                missing.append("TELEGRAM_BOT_TOKEN")
            if self.telegram_allowed_user_id is None:
                missing.append("TELEGRAM_ALLOWED_USER_ID")
            return missing

        def safe_summary(self) -> dict[str, Any]:
            return {
                "environment": self.environment,
                "log_level": self.log_level,
                "timezone": self.timezone,
                "telegram_allowed_user_id": self.telegram_allowed_user_id,
                "telegram_reject_unauthorized": self.telegram_reject_unauthorized,
                "database_path": str(self.database_path),
                "export_dir": str(self.export_dir),
                "llm_provider": self.llm_provider,
                "llm_model": self.llm_model,
                "llm_model_deep": self.llm_model_deep,
                "llm_timeout_seconds": self.llm_timeout_seconds,
                "request_timeout_seconds": self.request_timeout_seconds,
                "memory_recall_limit": self.memory_recall_limit,
                "openai_base_url": self.openai_base_url,
                "ollama_base_url": self.ollama_base_url,
                "ollama_model": self.ollama_model,
                "transcription_enabled": self.transcription_enabled,
                "transcription_provider": self.transcription_provider,
                "transcription_model": self.transcription_model,
                "voice_storage_dir": str(self.voice_storage_dir),
                "default_conversation_mode": self.default_conversation_mode,
                "default_language": self.default_language,
                "enable_meta_router": self.enable_meta_router,
            }


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached settings instance for the current process."""

    if _PYDANTIC_SETTINGS_AVAILABLE:
        settings = Settings()
        settings.database_path = _as_path(settings.database_path, DEFAULT_DATABASE_PATH)
        settings.export_dir = _as_path(settings.export_dir, DEFAULT_EXPORT_DIR)
        settings.voice_storage_dir = _as_path(settings.voice_storage_dir, DEFAULT_VOICE_STORAGE_DIR)
        return settings
    return Settings.from_env()
