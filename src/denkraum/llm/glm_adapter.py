"""GLM adapter using an OpenAI-compatible chat completions API shape."""

from __future__ import annotations

from typing import Any

import httpx

from denkraum.llm.base import (
    HTTPXLLMAdapter,
    LLMError,
    LLMRequest,
    LLMResponse,
    normalize_openai_usage,
    render_chat_messages,
)


class GLMAdapter(HTTPXLLMAdapter):
    """Adapter for GLM-style chat completion APIs."""

    def __init__(
        self,
        *,
        model: str,
        api_key: str | None,
        base_url: str,
        timeout_seconds: float = 30.0,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(
            provider_name="glm",
            model=model,
            timeout_seconds=timeout_seconds,
            http_client=http_client,
        )
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")

    async def generate(self, request: LLMRequest) -> LLMResponse:
        """Generate text using GLM's OpenAI-compatible endpoint."""

        if not self.api_key:
            return self.error_response(error="GLM_API_KEY is required for the GLM adapter")

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": render_chat_messages(request),
        }
        if request.temperature is not None:
            payload["temperature"] = request.temperature
        if request.max_tokens is not None:
            payload["max_tokens"] = request.max_tokens
        if request.response_format_hint is not None and request.response_format_hint.value == "json":
            payload["response_format"] = {"type": "json_object"}

        try:
            response_payload, latency = await self._request_json(
                method="POST",
                url=f"{self.base_url}/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json_payload=payload,
            )
            text = _extract_openai_text(response_payload, provider_name=self.provider_name)
            return LLMResponse(
                text=text,
                provider=self.provider_name,
                model=response_payload.get("model", self.model),
                latency_seconds=latency,
                token_usage=normalize_openai_usage(response_payload),
                raw_payload=response_payload,
            )
        except LLMError as exc:
            return self.error_response(error=str(exc))


def _extract_openai_text(payload: dict[str, Any], *, provider_name: str) -> str:
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        raise LLMError(f"{provider_name} response did not include any choices")
    first = choices[0]
    if not isinstance(first, dict):
        raise LLMError(f"{provider_name} returned an invalid choice payload")
    message = first.get("message")
    if not isinstance(message, dict):
        raise LLMError(f"{provider_name} choice did not contain a message object")
    content = message.get("content")
    if not isinstance(content, str):
        raise LLMError(f"{provider_name} message did not contain text content")
    return content.strip()
