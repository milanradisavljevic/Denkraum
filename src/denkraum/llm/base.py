"""Provider-agnostic LLM interfaces, models, and factory helpers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import StrEnum
import time
from typing import Any

import httpx


class MessageRole(StrEnum):
    """Chat message roles supported by the adapter abstraction."""

    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"


class ResponseFormatHint(StrEnum):
    """Optional downstream hint for the requested response shape."""

    TEXT = "text"
    JSON = "json"
    MARKDOWN = "markdown"


@dataclass(frozen=True, slots=True)
class ChatMessage:
    """One conversation message in provider-agnostic format."""

    role: MessageRole
    content: str


@dataclass(frozen=True, slots=True)
class TokenUsage:
    """Normalized token accounting when the provider exposes usage data."""

    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None


@dataclass(frozen=True, slots=True)
class LLMRequest:
    """Provider-agnostic chat request for text generation."""

    system_prompt: str
    conversation_messages: list[ChatMessage] = field(default_factory=list)
    temperature: float | None = None
    max_tokens: int | None = None
    response_format_hint: ResponseFormatHint | None = None


@dataclass(frozen=True, slots=True)
class LLMResponse:
    """Normalized result wrapper returned by all providers."""

    text: str
    provider: str
    model: str
    latency_seconds: float
    token_usage: TokenUsage | None = None
    raw_payload: dict[str, Any] | None = None
    error: str | None = None

    @property
    def ok(self) -> bool:
        """Return whether the provider call completed successfully."""

        return self.error is None


class LLMError(RuntimeError):
    """Provider-facing error raised when a call cannot be completed."""


class BaseLLMAdapter(ABC):
    """Common async interface for all Denkraum LLM providers."""

    provider_name: str
    model: str

    def __init__(self, *, provider_name: str, model: str, timeout_seconds: float = 30.0) -> None:
        self.provider_name = provider_name
        self.model = model
        self.timeout_seconds = timeout_seconds

    def error_response(self, *, error: str, latency_seconds: float = 0.0) -> LLMResponse:
        """Build a normalized error result for downstream callers."""

        return LLMResponse(
            text="",
            provider=self.provider_name,
            model=self.model,
            latency_seconds=latency_seconds,
            token_usage=None,
            raw_payload=None,
            error=error,
        )

    @abstractmethod
    async def generate(self, request: LLMRequest) -> LLMResponse:
        """Generate a completion for the given chat-style request."""


class HTTPXLLMAdapter(BaseLLMAdapter):
    """Small base class for providers accessed via HTTP APIs."""

    def __init__(
        self,
        *,
        provider_name: str,
        model: str,
        timeout_seconds: float = 30.0,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(provider_name=provider_name, model=model, timeout_seconds=timeout_seconds)
        self._http_client = http_client

    async def _request_json(
        self,
        *,
        method: str,
        url: str,
        headers: dict[str, str] | None = None,
        json_payload: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], float]:
        started = time.perf_counter()
        close_client = self._http_client is None
        client = self._http_client or httpx.AsyncClient(timeout=self.timeout_seconds)
        try:
            response = await client.request(
                method=method,
                url=url,
                headers=headers,
                json=json_payload,
            )
            response.raise_for_status()
            payload = response.json()
        except httpx.TimeoutException as exc:
            raise LLMError(f"{self.provider_name} request timed out after {self.timeout_seconds}s") from exc
        except httpx.HTTPStatusError as exc:
            detail = exc.response.text.strip()
            raise LLMError(
                f"{self.provider_name} returned HTTP {exc.response.status_code}: {detail or 'no body'}"
            ) from exc
        except httpx.HTTPError as exc:
            raise LLMError(f"{self.provider_name} request failed: {exc}") from exc
        finally:
            if close_client:
                await client.aclose()
        latency = time.perf_counter() - started
        if not isinstance(payload, dict):
            raise LLMError(f"{self.provider_name} returned a non-object JSON payload")
        return payload, latency


def render_chat_messages(request: LLMRequest) -> list[dict[str, str]]:
    """Convert a request into an OpenAI-compatible message list."""

    messages: list[dict[str, str]] = []
    system_prompt = request.system_prompt.strip()
    if system_prompt:
        messages.append({"role": MessageRole.SYSTEM.value, "content": system_prompt})
    for message in request.conversation_messages:
        messages.append({"role": message.role.value, "content": message.content})
    return messages


def normalize_openai_usage(payload: dict[str, Any]) -> TokenUsage | None:
    """Normalize token usage fields from OpenAI-compatible payloads."""

    usage = payload.get("usage")
    if not isinstance(usage, dict):
        return None
    return TokenUsage(
        input_tokens=usage.get("prompt_tokens"),
        output_tokens=usage.get("completion_tokens"),
        total_tokens=usage.get("total_tokens"),
    )


def normalize_ollama_usage(payload: dict[str, Any]) -> TokenUsage | None:
    """Normalize token usage fields from Ollama chat responses."""

    prompt_eval = payload.get("prompt_eval_count")
    eval_count = payload.get("eval_count")
    if prompt_eval is None and eval_count is None:
        return None
    total = None
    if isinstance(prompt_eval, int) and isinstance(eval_count, int):
        total = prompt_eval + eval_count
    return TokenUsage(
        input_tokens=prompt_eval if isinstance(prompt_eval, int) else None,
        output_tokens=eval_count if isinstance(eval_count, int) else None,
        total_tokens=total,
    )


def adapter_registry() -> dict[str, type[BaseLLMAdapter]]:
    """Return the provider registry used by the factory."""

    from denkraum.llm.glm_adapter import GLMAdapter
    from denkraum.llm.kimi_adapter import KimiAdapter
    from denkraum.llm.mock_adapter import MockAdapter
    from denkraum.llm.openai_adapter import OpenAIAdapter
    from denkraum.llm.ollama_adapter import OllamaAdapter

    return {
        "glm": GLMAdapter,
        "kimi": KimiAdapter,
        "mock": MockAdapter,
        "openai": OpenAIAdapter,
        "ollama": OllamaAdapter,
    }


def create_llm_adapter(
    settings: Any,
    *,
    provider_override: str | None = None,
    model_override: str | None = None,
    http_client: httpx.AsyncClient | None = None,
) -> BaseLLMAdapter:
    """Instantiate the active provider selected in configuration."""

    provider = str(provider_override or settings.llm_provider).strip().lower()
    registry = adapter_registry()
    if provider not in registry:
        raise ValueError(f"Unsupported LLM provider: {provider}")

    adapter_cls = registry[provider]
    timeout_seconds = getattr(settings, "llm_timeout_seconds", 30.0)
    resolved_model = model_override or settings.llm_model

    if provider == "glm":
        return adapter_cls(
            model=resolved_model,
            api_key=settings.glm_api_key,
            base_url=settings.glm_base_url,
            timeout_seconds=timeout_seconds,
            http_client=http_client,
        )
    if provider == "kimi":
        return adapter_cls(
            model=resolved_model,
            api_key=settings.kimi_api_key,
            base_url=settings.kimi_base_url,
            timeout_seconds=timeout_seconds,
            http_client=http_client,
        )
    if provider == "ollama":
        return adapter_cls(
            model=settings.ollama_model or resolved_model,
            base_url=settings.ollama_base_url,
            timeout_seconds=timeout_seconds,
            http_client=http_client,
        )
    if provider == "openai":
        return adapter_cls(
            model=resolved_model,
            api_key=settings.openai_api_key,
            base_url=settings.openai_base_url,
            timeout_seconds=timeout_seconds,
            http_client=http_client,
        )
    return adapter_cls(model=resolved_model, timeout_seconds=timeout_seconds)
