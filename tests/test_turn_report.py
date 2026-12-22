import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "turn_report", Path(__file__).parent.parent / "scripts" / "turn_report.py"
)
assert spec is not None
assert spec.loader is not None
turn_report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(turn_report)


def test_report_counts_gaps_overlaps_and_turns() -> None:
    events = [
        {"k": "speech", "voice": "v1", "start": 0.0, "end": 4.0},
        {"k": "speech", "voice": "v2", "start": 4.5, "end": 8.0},
        {"k": "speech", "voice": "v1", "start": 7.5, "end": 9.0},
        {
            "k": "turn",
            "t": 9.5,
            "why": "you were addressed by name",
            "spoke": True,
            "first_speech_ms": 1200,
            "stale": False,
            "cancelled": False,
        },
        {"k": "persona", "t": 10.7, "speaking": True},
        {"k": "persona", "t": 13.0, "speaking": False},
        {"k": "cut_off", "t": 12.0},
    ]
    text = turn_report.report(events)
    assert "3 utterances, 1 cut-offs" in text
    assert "1 overlaps (50%)" in text
    assert "spoke in 1" in text
    assert "first word after 1.2s" in text
