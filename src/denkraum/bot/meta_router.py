"""Detect and answer operational bot questions before they enter reflection."""

from __future__ import annotations

from dataclasses import dataclass

from denkraum.conversation.models import ConversationSession
from denkraum.language import SupportedLanguage


@dataclass(frozen=True, slots=True)
class MetaReply:
    """Direct operational reply that should bypass reflective processing."""

    text: str
    kind: str


MODEL_MARKERS = (
    "welches modell",
    "welchem llm",
    "mock modus",
    "mock mode",
    "which model",
    "which llm",
    "what model",
    "connected to",
    "provider",
)

HELP_MARKERS = ("hilfe", "help", "commands", "befehle")
LENS_MARKERS = ("welche linse", "which lens", "current lens", "aktuelle linse")
THINKER_MARKERS = ("welcher denker", "which thinker", "current thinker", "aktiver denker")


def route_meta_message(
    *,
    text: str,
    language: SupportedLanguage,
    session: ConversationSession | None,
    provider: str,
    model: str,
) -> MetaReply | None:
    """Return a direct operational reply for obvious meta questions."""

    lowered = " ".join(text.lower().split())
    if any(marker in lowered for marker in MODEL_MARKERS):
        return MetaReply(
            kind="runtime",
            text=_runtime_text(language=language, session=session, provider=provider, model=model),
        )
    if any(marker in lowered for marker in HELP_MARKERS):
        return MetaReply(
            kind="help_hint",
            text=(
                "Das ist eher eine Produktfrage als Reflexionsmaterial. Nutze /help fur die komplette Ubersicht."
                if language is SupportedLanguage.DE
                else "That sounds like a product question rather than reflection material. Use /help for the full overview."
            ),
        )
    if any(marker in lowered for marker in LENS_MARKERS):
        return MetaReply(
            kind="lens",
            text=(
                f"Aktuelle Linse: {session.lens.value if session else 'neutral'}"
                if language is SupportedLanguage.DE
                else f"Current lens: {session.lens.value if session else 'neutral'}"
            ),
        )
    if any(marker in lowered for marker in THINKER_MARKERS):
        return MetaReply(
            kind="thinker",
            text=(
                f"Aktueller Denker: {session.thinker or 'keiner'}"
                if language is SupportedLanguage.DE
                else f"Current thinker: {session.thinker or 'none'}"
            ),
        )
    return None


def _runtime_text(
    *,
    language: SupportedLanguage,
    session: ConversationSession | None,
    provider: str,
    model: str,
) -> str:
    if language is SupportedLanguage.DE:
        lines = [
            "Runtime",
            f"Provider: {provider}",
            f"Modell: {model}",
            f"Sprache: {session.preferred_language.value if session else language.value}",
            f"Linse: {session.lens.value if session else 'neutral'}",
            f"Denker: {(session.thinker or 'keiner') if session else 'keiner'}",
        ]
        return "\n".join(lines)
    lines = [
        "Runtime",
        f"Provider: {provider}",
        f"Model: {model}",
        f"Language: {session.preferred_language.value if session else language.value}",
        f"Lens: {session.lens.value if session else 'neutral'}",
        f"Thinker: {(session.thinker or 'none') if session else 'none'}",
    ]
    return "\n".join(lines)
