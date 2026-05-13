"""Shared heuristics for deciding whether material is reflective enough."""

from __future__ import annotations

import re


WORD_RE = re.compile(r"[A-Za-zA-Z\u00c4\u00d6\u00dc\u00e4\u00f6\u00fc\u00df']{3,}")

META_MARKERS = (
    "which model",
    "which llm",
    "what model",
    "mock mode",
    "mock modus",
    "welches modell",
    "welchem llm",
    "provider",
    "command",
    "befehl",
)

PRESSURE_MARKERS = (
    "conflict",
    "pressure",
    "uncertain",
    "uncertainty",
    "contradiction",
    "fear",
    "avoid",
    "delay",
    "love",
    "guilt",
    "stress",
    "stuck",
    "ambivalent",
    "druck",
    "widerspruch",
    "ungewiss",
    "angst",
    "vermeide",
    "aufschieb",
    "liebe",
    "schuld",
    "konflikt",
)


def substantive_word_count(text: str) -> int:
    """Return a rough count of substantive words."""

    return len(WORD_RE.findall(text))


def is_meta_material(text: str) -> bool:
    """Return whether the material is obviously about the bot/runtime itself."""

    lowered = text.lower()
    return any(marker in lowered for marker in META_MARKERS)


def has_reflective_pressure(text: str) -> bool:
    """Return whether the text contains conflict or pressure markers."""

    lowered = text.lower()
    return any(marker in lowered for marker in PRESSURE_MARKERS)


def has_enough_reflective_signal(text: str, *, min_words: int = 16) -> bool:
    """Return whether the text is substantial enough for deeper inference."""

    if is_meta_material(text):
        return False
    return substantive_word_count(text) >= min_words and has_reflective_pressure(text)
