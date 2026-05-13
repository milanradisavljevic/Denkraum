from __future__ import annotations

from datetime import UTC, datetime

from denkraum.insights.dialectical_mirror import DialecticalMirror
from denkraum.insights.mirror_formatter import format_mirror_for_storage, format_mirror_for_telegram


def test_mirror_formatter_renders_clean_telegram_text():
    mirror = DialecticalMirror(
        control="What you control is whether you stay in contact with the fact pattern.",
        distortion="You are treating possibility as evidence.",
        avoidance="You have not named what consequence you would actually accept.",
        future_self_72h="Wait for one observable fact, then decide from there.",
        relevant_memory_note="Earlier note: delay kept dressing itself up as prudence.",
        compressed_truth="You want certainty from a situation that cannot offer it yet.",
        generated_at=datetime(2026, 3, 17, 12, 0, tzinfo=UTC),
    )

    rendered = format_mirror_for_telegram(mirror)

    assert rendered.startswith("Dialectical Mirror")
    assert "Control\nWhat you control is whether you stay in contact with the fact pattern." in rendered
    assert "Relevant memory\nEarlier note: delay kept dressing itself up as prudence." in rendered
    assert rendered == format_mirror_for_storage(mirror)
