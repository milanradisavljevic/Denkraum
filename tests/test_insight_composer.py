from __future__ import annotations

import pytest

from denkraum.insights.insight_composer import (
    StructuredInsight,
    compose_insight_from_response,
    output_contract,
    parse_model_output,
    safe_render_user_text,
)
from denkraum.llm.base import ChatMessage, LLMRequest, MessageRole
from denkraum.llm.mock_adapter import MockAdapter


def test_output_contract_contains_expected_fields():
    contract = output_contract()

    assert "hidden_thesis" in contract
    assert "final_insight" in contract
    assert "saveable_entry" in contract


def test_parser_accepts_valid_json_contract():
    raw = """
    {
      "hidden_thesis": "You want relief without the cost of choosing.",
      "clarifying_question_1": "What cost are you avoiding?",
      "clarifying_question_2": "What would clarity obligate you to do?",
      "mirror_control": "You are trying to manage the reaction before speaking.",
      "mirror_distortion": "You are treating discomfort as a warning of error.",
      "mirror_avoidance": "You are avoiding the social price of honesty.",
      "mirror_future_self": "Your future self would prefer one clean consequence.",
      "relevant_memory_note": "This resembles the earlier pattern of over-agreeing.",
      "final_insight": "The uncertainty is exaggerated; the real resistance is to consequence.",
      "compressed_truth": "You know enough, but you do not want the cost.",
      "saveable_entry": "I keep calling this uncertainty, but the harder truth is that I resist the price of a clear choice."
    }
    """

    result = parse_model_output(raw)

    assert result.recovered is False
    assert result.insight.hidden_thesis == "You want relief without the cost of choosing."
    assert result.insight.final_insight is not None


def test_parser_recovers_from_malformed_output():
    result = parse_model_output('{"final_insight": "Broken"')

    assert result.recovered is True
    assert "Broken" in result.insight.final_insight
    assert result.insight.saveable_entry is not None


@pytest.mark.asyncio
async def test_mock_adapter_output_can_be_recovered_without_exposing_raw_json():
    adapter = MockAdapter(model="mock-v1")
    response = await adapter.generate(
        LLMRequest(
            system_prompt="You are Denkraum.",
            conversation_messages=[ChatMessage(role=MessageRole.USER, content="I keep hesitating.")],
        )
    )

    result = compose_insight_from_response(response)
    rendered = safe_render_user_text(result)

    assert result.recovered is True
    assert isinstance(result.insight, StructuredInsight)
    assert "Mock reflection placeholder." in result.insight.final_insight
    assert "{" not in rendered


def test_response_errors_are_preserved_in_recovery_text():
    from denkraum.llm.base import LLMResponse

    result = compose_insight_from_response(
        LLMResponse(
            text="",
            provider="glm",
            model="glm-4.5",
            latency_seconds=0.1,
            error="glm returned HTTP 400: model not found",
        )
    )

    assert result.recovered is True
    assert "model not found" in result.insight.final_insight
