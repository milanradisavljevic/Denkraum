from __future__ import annotations

import importlib


MODULES = [
    "denkraum",
    "denkraum.app",
    "denkraum.config",
    "denkraum.language",
    "denkraum.logging_setup",
    "denkraum.bot.auth",
    "denkraum.bot.commands",
    "denkraum.bot.handlers",
    "denkraum.bot.meta_router",
    "denkraum.bot.telegram_bot",
    "denkraum.conversation.modes",
    "denkraum.conversation.prompts",
    "denkraum.conversation.state_machine",
    "denkraum.conversation.session_manager",
    "denkraum.conversation.models",
    "denkraum.insights.dialectical_mirror",
    "denkraum.insights.hidden_thesis",
    "denkraum.insights.internal_parliament",
    "denkraum.insights.loop_detector",
    "denkraum.insights.mirror_formatter",
    "denkraum.insights.memory_recall",
    "denkraum.insights.signal",
    "denkraum.insights.insight_composer",
    "denkraum.memory.models",
    "denkraum.memory.repository",
    "denkraum.memory.sqlite_store",
    "denkraum.llm.base",
    "denkraum.llm.router",
    "denkraum.llm.glm_adapter",
    "denkraum.llm.kimi_adapter",
    "denkraum.llm.ollama_adapter",
    "denkraum.llm.openai_adapter",
    "denkraum.llm.mock_adapter",
    "denkraum.voice.transcription",
    "denkraum.export.markdown_export",
]


def test_modules_import():
    for module_name in MODULES:
        importlib.import_module(module_name)
