"""Task-aware adapter routing for local dialogue versus weekly synthesis."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from denkraum.llm.base import BaseLLMAdapter, create_llm_adapter


class LLMTask(StrEnum):
    """Named routing targets for the current Denkraum runtime."""

    CONVERSATION = "conversation"
    WEEKLY_SYNTHESIS = "weekly_synthesis"


class LLMRouter:
    """Route runtime tasks to the appropriate provider adapter."""

    def __init__(self, settings: Any) -> None:
        self.settings = settings
        self._conversation_adapter = create_llm_adapter(
            settings,
            provider_override=self._conversation_provider(),
        )
        self._weekly_adapter = create_llm_adapter(
            settings,
            provider_override="openai",
            model_override=self._weekly_model(),
        )

    def select_adapter(self, task: LLMTask) -> BaseLLMAdapter:
        """Return the adapter assigned to the requested task."""

        if task is LLMTask.WEEKLY_SYNTHESIS:
            return self._weekly_adapter
        return self._conversation_adapter

    def _conversation_provider(self) -> str:
        provider = str(getattr(self.settings, "llm_provider", "ollama")).strip().lower()
        return provider or "ollama"

    def _weekly_model(self) -> str | None:
        model = getattr(self.settings, "llm_model_deep", None)
        if isinstance(model, str) and model.strip():
            return model.strip()
        return None
