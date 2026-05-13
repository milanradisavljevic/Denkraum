from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from denkraum.export.markdown_export import export_recent_entries_markdown, export_weekly_report_markdown
from denkraum.memory.models import JournalEntry


def _entry(*, entry_id: int, mode: str = "deep") -> JournalEntry:
    return JournalEntry(
        entry_id=entry_id,
        session_id=entry_id,
        user_id=5,
        mode=mode,
        lens="skeptical",
        body="I kept circling the same tension instead of resolving it.",
        summary="Clarity appeared before action did.",
        hidden_thesis="I wanted the consequence to become easier before acting.",
        relevant_memory_note="Earlier note: delay was fear dressed as prudence.",
        compressed_truth="Delay kept charging interest.",
        saveable_entry="The pattern was not confusion but postponed consequence.",
        score_metadata={
            "weekly_report": {
                "recurring_tensions": "Relief versus consequence.",
                "unfinished_questions": "What consequence still feels too expensive?",
                "repeated_emotional_signatures": "Delay, pressure, reluctant clarity.",
                "unwritten_sentence": "You keep asking time to solve what only a cleaner decision will solve.",
            }
        },
        created_at=datetime(2026, 3, 17, 8, 0, tzinfo=UTC),
        updated_at=datetime(2026, 3, 17, 8, 0, tzinfo=UTC),
    )


def test_export_recent_entries_markdown_creates_archival_file(tmp_path: Path):
    path = export_recent_entries_markdown(
        entries=[_entry(entry_id=1), _entry(entry_id=2, mode="weekly")],
        output_dir=tmp_path,
    )

    content = path.read_text(encoding="utf-8")

    assert path.exists()
    assert "# Denkraum Recent Export" in content
    assert "## Entry 1" in content
    assert "### Hidden Thesis" in content
    assert "### Weekly Report" in content


def test_export_weekly_report_markdown_highlights_weekly_sections(tmp_path: Path):
    path = export_weekly_report_markdown(
        entry=_entry(entry_id=3, mode="weekly"),
        output_dir=tmp_path,
    )

    content = path.read_text(encoding="utf-8")

    assert path.exists()
    assert "# Denkraum Weekly Report" in content
    assert "## Recurring tensions" in content
    assert "## One unwritten sentence" in content
