from __future__ import annotations

import httpx
import pytest

from denkraum.config import Settings
from denkraum.llm.base import (
    ChatMessage,
    LLMRequest,
    MessageRole,
    ResponseFormatHint,
    create_llm_adapter,
)
from denkraum.llm.glm_adapter import GLMAdapter
from denkraum.llm.kimi_adapter import KimiAdapter
from denkraum.llm.mock_adapter import MockAdapter
from denkraum.llm.openai_adapter import OpenAIAdapter
from denkraum.llm.ollama_adapter import OllamaAdapter
from denkraum.llm.router import LLMRouter, LLMTask


@pytest.mark.asyncio
async def test_mock_adapter_returns_deterministic_response():
    adapter = MockAdapter(model="mock-v1")
    request = LLMRequest(
        system_prompt="You are calm.",
        conversation_messages=[ChatMessage(role=MessageRole.USER, content="I feel split.")],
    )

    response = await adapter.generate(request)

    assert response.ok is True
    assert response.provider == "mock"
    assert response.model == "mock-v1"
    assert "Mock reflection placeholder." in response.text
    assert response.token_usage is not None
    assert response.error is None


def test_factory_selects_active_provider():
    glm_settings = Settings(
        llm_provider="glm",
        llm_model="glm-4",
        glm_api_key="glm-key",
        glm_base_url="https://glm.example",
        llm_timeout_seconds=12.5,
    )
    kimi_settings = Settings(
        llm_provider="kimi",
        llm_model="kimi-latest",
        kimi_api_key="kimi-key",
        kimi_base_url="https://kimi.example",
        llm_timeout_seconds=11.0,
    )
    ollama_settings = Settings(
        llm_provider="ollama",
        llm_model="unused-fallback",
        ollama_model="llama3.2",
        ollama_base_url="http://localhost:11434",
        llm_timeout_seconds=9.0,
    )
    openai_settings = Settings(
        llm_provider="openai",
        llm_model="gpt-4o-mini",
        openai_api_key="openai-key",
        openai_base_url="https://api.openai.com/v1",
        llm_timeout_seconds=7.0,
    )
    mock_settings = Settings(llm_provider="mock", llm_model="mock-v1", llm_timeout_seconds=8.0)

    glm_adapter = create_llm_adapter(glm_settings)
    kimi_adapter = create_llm_adapter(kimi_settings)
    ollama_adapter = create_llm_adapter(ollama_settings)
    openai_adapter = create_llm_adapter(openai_settings)
    mock_adapter = create_llm_adapter(mock_settings)
    overridden_openai = create_llm_adapter(
        ollama_settings,
        provider_override="openai",
        model_override="gpt-4o",
    )

    assert isinstance(glm_adapter, GLMAdapter)
    assert glm_adapter.timeout_seconds == 12.5
    assert isinstance(kimi_adapter, KimiAdapter)
    assert kimi_adapter.timeout_seconds == 11.0
    assert isinstance(ollama_adapter, OllamaAdapter)
    assert ollama_adapter.model == "llama3.2"
    assert isinstance(openai_adapter, OpenAIAdapter)
    assert openai_adapter.timeout_seconds == 7.0
    assert isinstance(mock_adapter, MockAdapter)
    assert mock_adapter.timeout_seconds == 8.0
    assert isinstance(overridden_openai, OpenAIAdapter)
    assert overridden_openai.model == "gpt-4o"


def test_router_sends_conversation_local_and_weekly_to_openai():
    settings = Settings(
        llm_provider="ollama",
        llm_model="qwen3.5:27b",
        ollama_model="qwen3.5:27b",
        ollama_base_url="http://localhost:11434",
        llm_model_deep="gpt-4o",
        openai_api_key="openai-key",
        openai_base_url="https://api.openai.com/v1",
    )

    router = LLMRouter(settings)

    conversation = router.select_adapter(LLMTask.CONVERSATION)
    weekly = router.select_adapter(LLMTask.WEEKLY_SYNTHESIS)

    assert isinstance(conversation, OllamaAdapter)
    assert conversation.model == "qwen3.5:27b"
    assert isinstance(weekly, OpenAIAdapter)
    assert weekly.model == "gpt-4o"


def test_router_preserves_mock_for_conversation_tests():
    settings = Settings(
        llm_provider="mock",
        llm_model="mock-v1",
        llm_model_deep="gpt-4o",
        openai_api_key="openai-key",
        openai_base_url="https://api.openai.com/v1",
    )

    router = LLMRouter(settings)

    assert isinstance(router.select_adapter(LLMTask.CONVERSATION), MockAdapter)
    assert isinstance(router.select_adapter(LLMTask.WEEKLY_SYNTHESIS), OpenAIAdapter)


def test_router_respects_explicit_openai_conversation_provider():
    settings = Settings(
        llm_provider="openai",
        llm_model="gpt-4o-mini",
        llm_model_deep="gpt-4o",
        openai_api_key="openai-key",
        openai_base_url="https://api.openai.com/v1",
    )

    router = LLMRouter(settings)

    conversation = router.select_adapter(LLMTask.CONVERSATION)

    assert isinstance(conversation, OpenAIAdapter)
    assert conversation.model == "gpt-4o-mini"


@pytest.mark.asyncio
async def test_ollama_adapter_uses_http_transport_without_real_network():
    async def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/chat"
        payload = __import__("json").loads(request.content.decode("utf-8"))
        assert payload["model"] == "llama3.2"
        assert payload["stream"] is False
        assert payload["messages"][0]["role"] == "system"
        assert payload["messages"][1]["role"] == "user"
        return httpx.Response(
            200,
            json={
                "model": "llama3.2",
                "message": {"role": "assistant", "content": "A local answer."},
                "prompt_eval_count": 9,
                "eval_count": 5,
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    adapter = OllamaAdapter(
        model="llama3.2",
        base_url="http://localhost:11434",
        timeout_seconds=5.0,
        http_client=client,
    )
    request = LLMRequest(
        system_prompt="You are precise.",
        conversation_messages=[ChatMessage(role=MessageRole.USER, content="Summarize this.")],
        temperature=0.2,
        max_tokens=128,
        response_format_hint=ResponseFormatHint.JSON,
    )

    response = await adapter.generate(request)
    await client.aclose()

    assert response.ok is True
    assert response.provider == "ollama"
    assert response.text == "A local answer."
    assert response.token_usage is not None
    assert response.token_usage.total_tokens == 14


@pytest.mark.asyncio
async def test_glm_adapter_reports_missing_api_key_as_error_result():
    adapter = GLMAdapter(model="glm-4", api_key=None, base_url="https://glm.example")
    request = LLMRequest(
        system_prompt="You are calm.",
        conversation_messages=[ChatMessage(role=MessageRole.USER, content="Hello")],
    )

    response = await adapter.generate(request)

    assert response.ok is False
    assert response.error == "GLM_API_KEY is required for the GLM adapter"


@pytest.mark.asyncio
async def test_openai_adapter_uses_http_transport_without_real_network():
    async def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions"
        payload = __import__("json").loads(request.content.decode("utf-8"))
        assert payload["model"] == "gpt-4o-mini"
        assert payload["messages"][0]["role"] == "system"
        assert payload["messages"][1]["role"] == "user"
        return httpx.Response(
            200,
            json={
                "model": "gpt-4o-mini",
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "A careful answer.",
                        }
                    }
                ],
                "usage": {
                    "prompt_tokens": 11,
                    "completion_tokens": 7,
                    "total_tokens": 18,
                },
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    adapter = OpenAIAdapter(
        model="gpt-4o-mini",
        api_key="openai-key",
        base_url="https://api.openai.com/v1",
        timeout_seconds=5.0,
        http_client=client,
    )
    request = LLMRequest(
        system_prompt="You are precise.",
        conversation_messages=[ChatMessage(role=MessageRole.USER, content="Summarize this.")],
        temperature=0.2,
        max_tokens=128,
        response_format_hint=ResponseFormatHint.JSON,
    )

    response = await adapter.generate(request)
    await client.aclose()

    assert response.ok is True
    assert response.provider == "openai"
    assert response.text == "A careful answer."
    assert response.token_usage is not None
    assert response.token_usage.total_tokens == 18
