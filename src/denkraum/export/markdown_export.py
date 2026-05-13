"""Markdown export utilities for saved entries and weekly reports."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
import re
from typing import Iterable

from denkraum.memory.models import JournalEntry


def export_recent_entries_markdown(
    *,
    entries: Iterable[JournalEntry],
    output_dir: Path,
    title: str = "Denkraum Recent Export",
) -> Path:
    """Export a bundle of saved entries to one archival-friendly Markdown file."""

    entry_list = list(entries)
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    filename = f"{_slugify(title)}-{timestamp}.md"
    path = output_dir / filename
    lines = [
        f"# {title}",
        "",
        f"Generated: {datetime.now(UTC).isoformat()}",
        f"Entries: {len(entry_list)}",
        "",
    ]
    for index, entry in enumerate(entry_list, start=1):
        lines.extend(_render_entry(entry=entry, index=index))
        lines.append("")
    path.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")
    return path


def export_weekly_report_markdown(
    *,
    entry: JournalEntry,
    output_dir: Path,
) -> Path:
    """Export one weekly entry with its meta-insight fields emphasized."""

    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    filename = f"weekly-report-{entry.entry_id or 'draft'}-{timestamp}.md"
    path = output_dir / filename
    path.write_text("\n".join(_render_weekly_report(entry)).strip() + "\n", encoding="utf-8")
    return path


def _render_entry(*, entry: JournalEntry, index: int) -> list[str]:
    lines = [
        f"## Entry {index}",
        "",
        f"- Entry ID: {entry.entry_id or 'unsaved'}",
        f"- Created: {entry.created_at.isoformat()}",
        f"- Mode: `{entry.mode}`",
        f"- Lens: `{entry.lens}`",
        f"- Language: `{entry.preferred_language}`",
        f"- Thinker: `{entry.thinker or 'none'}`",
    ]
    if entry.summary:
        lines.extend(["", "### Summary", "", entry.summary])
    if entry.hidden_thesis:
        lines.extend(["", "### Hidden Thesis", "", entry.hidden_thesis])
    if entry.relevant_memory_note:
        lines.extend(["", "### Relevant Memory", "", entry.relevant_memory_note])
    if entry.mirror_text:
        lines.extend(["", "### Dialectical Mirror", "", entry.mirror_text])
    weekly_lines = _render_weekly_sections(entry)
    if weekly_lines:
        lines.extend(["", "### Weekly Report", ""] + weekly_lines)
    if entry.compressed_truth:
        lines.extend(["", "### Compressed Truth", "", entry.compressed_truth])
    if entry.saveable_entry:
        lines.extend(["", "### Saveable Entry", "", entry.saveable_entry])
    lines.extend(["", "### Body", "", entry.body])
    if entry.loop_tags:
        lines.extend(["", f"Loop tags: {', '.join(entry.loop_tags)}"])
    return lines


def _render_weekly_report(entry: JournalEntry) -> list[str]:
    lines = [
        "# Denkraum Weekly Report",
        "",
        f"- Entry ID: {entry.entry_id or 'unsaved'}",
        f"- Created: {entry.created_at.isoformat()}",
        f"- Lens: `{entry.lens}`",
        f"- Language: `{entry.preferred_language}`",
        f"- Thinker: `{entry.thinker or 'none'}`",
        "",
    ]
    if entry.summary:
        lines.extend(["## Weekly View", "", entry.summary, ""])
    lines.extend(_render_weekly_sections(entry, as_sections=True))
    if entry.relevant_memory_note:
        lines.extend(["## Relevant Memory", "", entry.relevant_memory_note, ""])
    if entry.saveable_entry:
        lines.extend(["## Saveable Entry", "", entry.saveable_entry, ""])
    lines.extend(["## Body", "", entry.body])
    return lines


def _render_weekly_sections(entry: JournalEntry, *, as_sections: bool = False) -> list[str]:
    weekly = entry.score_metadata.get("weekly_report", {})
    if not isinstance(weekly, dict):
        return []

    fields = [
        ("Recurring tensions", weekly.get("recurring_tensions")),
        ("Unfinished questions", weekly.get("unfinished_questions")),
        ("Repeated signatures", weekly.get("repeated_emotional_signatures")),
        ("One unwritten sentence", weekly.get("unwritten_sentence")),
    ]
    lines: list[str] = []
    for title, value in fields:
        if not value:
            continue
        if as_sections:
            lines.extend([f"## {title}", "", str(value), ""])
        else:
            lines.extend([f"**{title}:** {value}"])
    return lines


def _slugify(value: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "-", value.strip().lower())
    return cleaned.strip("-") or "denkraum-export"
