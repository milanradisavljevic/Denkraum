"""Language detection and small localization helpers for Denkraum."""

from __future__ import annotations

from enum import StrEnum
import re


class SupportedLanguage(StrEnum):
    """Supported user-facing languages in Denkraum."""

    DE = "de"
    EN = "en"


GERMAN_MARKERS = {
    "der",
    "die",
    "das",
    "und",
    "ich",
    "nicht",
    "ist",
    "ein",
    "eine",
    "heute",
    "welche",
    "welches",
    "deutsch",
    "gut",
    "tag",
    "modul",
    "modus",
    "welchem",
}

ENGLISH_MARKERS = {
    "the",
    "and",
    "this",
    "that",
    "what",
    "which",
    "can",
    "tell",
    "model",
    "connected",
    "today",
    "good",
    "day",
    "mode",
    "english",
}

TOKEN_RE = re.compile(r"[A-Za-zA-Z\u00c4\u00d6\u00dc\u00e4\u00f6\u00fc\u00df']+")


def normalize_language(raw: str | None, default: SupportedLanguage = SupportedLanguage.DE) -> SupportedLanguage:
    """Normalize a language key with a stable default."""

    if raw is None:
        return default
    candidate = raw.strip().lower()
    if candidate in {SupportedLanguage.DE.value, "deutsch", "german"}:
        return SupportedLanguage.DE
    if candidate in {SupportedLanguage.EN.value, "english"}:
        return SupportedLanguage.EN
    return default


def detect_language(text: str, default: SupportedLanguage = SupportedLanguage.DE) -> SupportedLanguage:
    """Detect whether a message is more likely German or English."""

    stripped = text.strip()
    if not stripped:
        return default
    lowered = stripped.lower()
    if any(char in lowered for char in ("ä", "ö", "ü", "ß")):
        return SupportedLanguage.DE
    tokens = {token.lower() for token in TOKEN_RE.findall(lowered)}
    german_score = sum(1 for token in tokens if token in GERMAN_MARKERS)
    english_score = sum(1 for token in tokens if token in ENGLISH_MARKERS)
    if german_score > english_score:
        return SupportedLanguage.DE
    if english_score > german_score:
        return SupportedLanguage.EN
    return default


def choose_reply_language(
    *,
    preferred: SupportedLanguage | None,
    latest_text: str | None,
    default: SupportedLanguage = SupportedLanguage.DE,
) -> SupportedLanguage:
    """Choose the reply language from explicit preference and latest user text."""

    base = preferred or default
    if latest_text is None or not latest_text.strip():
        return base
    return detect_language(latest_text, default=base)


def yes_no(value: bool, language: SupportedLanguage) -> str:
    """Return a localized yes/no token."""

    if language is SupportedLanguage.DE:
        return "ja" if value else "nein"
    return "yes" if value else "no"
