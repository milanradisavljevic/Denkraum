"""Mock adapter for tests and local development."""

from __future__ import annotations

import time

from denkraum.llm.base import BaseLLMAdapter, LLMRequest, LLMResponse, TokenUsage


class MockAdapter(BaseLLMAdapter):
    """Deterministic provider used for tests and local scaffolding."""

    def __init__(
        self,
        *,
        model: str,
        timeout_seconds: float = 30.0,
        canned_text: str | None = None,
    ) -> None:
        super().__init__(provider_name="mock", model=model, timeout_seconds=timeout_seconds)
        self.canned_text = canned_text

    async def generate(self, request: LLMRequest) -> LLMResponse:
        """Return a deterministic completion without any external IO."""

        started = time.perf_counter()
        last_message = request.conversation_messages[-1].content if request.conversation_messages else ""
        text = self.canned_text or (
            "Mock reflection placeholder. "
            f"System prompt length: {len(request.system_prompt.strip())}. "
            f"Latest message length: {len(last_message.strip())}."
        )
        latency = time.perf_counter() - started
        return LLMResponse(
            text=text,
            provider=self.provider_name,
            model=self.model,
            latency_seconds=latency,
            token_usage=TokenUsage(
                input_tokens=len(request.system_prompt.split()) + len(last_message.split()),
                output_tokens=len(text.split()),
                total_tokens=(len(request.system_prompt.split()) + len(last_message.split()) + len(text.split())),
            ),
            raw_payload={"provider": self.provider_name, "mock": True},
        )
