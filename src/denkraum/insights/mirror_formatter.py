"""Formatting helpers for Dialectical Mirror output."""

from __future__ import annotations

from typing import Protocol

from denkraum.language import SupportedLanguage


class MirrorRenderable(Protocol):
    """Minimal shape required to format a mirror cleanly."""

    control: str
    distortion: str
    avoidance: str
    future_self_72h: str
    relevant_memory_note: str | None
    compressed_truth: str | None


def format_mirror_for_telegram(
    mirror: MirrorRenderable,
    *,
    language: SupportedLanguage = SupportedLanguage.EN,
) -> str:
    """Render a mirror as concise Telegram-ready text."""

    title = "Dialektischer Spiegel" if language is SupportedLanguage.DE else "Dialectical Mirror"
    control = "Kontrolle" if language is SupportedLanguage.DE else "Control"
    distortion = "Verzerrung" if language is SupportedLanguage.DE else "Distortion"
    avoidance = "Vermeidung" if language is SupportedLanguage.DE else "Avoidance"
    future_self = "72-Stunden-Selbst" if language is SupportedLanguage.DE else "72-hour self"
    relevant_memory = "Relevante Erinnerung" if language is SupportedLanguage.DE else "Relevant memory"
    compressed_truth = "Verdichtete Wahrheit" if language is SupportedLanguage.DE else "Compressed truth"
    lines = [
        title,
        "",
        control,
        mirror.control,
        "",
        distortion,
        mirror.distortion,
        "",
        avoidance,
        mirror.avoidance,
        "",
        future_self,
        mirror.future_self_72h,
    ]
    if mirror.relevant_memory_note:
        lines.extend(["", relevant_memory, mirror.relevant_memory_note])
    if mirror.compressed_truth:
        lines.extend(["", compressed_truth, mirror.compressed_truth])
    return "\n".join(lines).strip()


def format_mirror_for_storage(
    mirror: MirrorRenderable,
    *,
    language: SupportedLanguage = SupportedLanguage.EN,
) -> str:
    """Render a mirror for durable storage and export."""

    return format_mirror_for_telegram(mirror, language=language)
