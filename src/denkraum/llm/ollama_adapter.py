"""Ollama adapter using the local HTTP chat API."""

from __future__ import annotations

from typing import Any

import httpx

from denkraum.llm.base import (
    HTTPXLLMAdapter,
    LLMError,
    LLMRequest,
    LLMResponse,
    normalize_ollama_usage,
    render_chat_messages,
)


class OllamaAdapter(HTTPXLLMAdapter):
    """Adapter for the local Ollama HTTP API."""

    def __init__(
        self,
        *,
        model: str,
        base_url: str,
        timeout_seconds: float = 30.0,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(
            provider_name="ollama",
            model=model,
            timeout_seconds=timeout_seconds,
            http_client=http_client,
        )
        self.base_url = base_url.rstrip("/")

    async def generate(self, request: LLMRequest) -> LLMResponse:
        """Generate text using Ollama's local chat endpoint."""

        options: dict[str, Any] = {}
        if request.temperature is not None:
            options["temperature"] = request.temperature
        if request.max_tokens is not None:
            options["num_predict"] = request.max_tokens

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": render_chat_messages(request),
            "stream": False,
        }
        if options:
            payload["options"] = options
        if request.response_format_hint is not None and request.response_format_hint.value == "json":
            payload["format"] = "json"

        try:
            response_payload, latency = await self._request_json(
                method="POST",
                url=f"{self.base_url}/api/chat",
                headers={"Content-Type": "application/json"},
                json_payload=payload,
            )
            text = _extract_ollama_text(response_payload)
            return LLMResponse(
                text=text,
                provider=self.provider_name,
                model=response_payload.get("model", self.model),
                latency_seconds=latency,
                token_usage=normalize_ollama_usage(response_payload),
                raw_payload=response_payload,
            )
        except LLMError as exc:
            return self.error_response(error=str(exc))


def _extract_ollama_text(payload: dict[str, Any]) -> str:
    message = payload.get("message")
    if not isinstance(message, dict):
        raise LLMError("ollama response did not include a message object")
    content = message.get("content")
    if not isinstance(content, str):
        raise LLMError("ollama message did not contain text content")
    return content.strip()
