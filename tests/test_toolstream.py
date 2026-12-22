from __future__ import annotations

import json
import random

import pytest

from cumulus.brain.toolstream import (
    StringFieldStream,
    ToolCallAssembler,
    ToolCompleted,
    ToolStarted,
    ToolTextDelta,
)

CASES = [
    {"text": "Hello team!", "emotion": "happy"},
    {"emotion": "shy", "text": "Um, yes — I think so."},
    {"text": 'Quotes "inside", backslash \\ and newline\nend'},
    {"text": "Emoji \U0001f600 and accents éè and CJK 中"},
    {"note": {"text": "nested must be ignored"}, "text": "outer wins"},
    {"tags": ["text", "x"], "text": "after an array"},
    {"text": ""},
]


def _split_randomly(s: str, rng: random.Random) -> list[str]:
    parts, i = [], 0
    while i < len(s):
        step = rng.randint(1, 4)
        parts.append(s[i : i + step])
        i += step
    return parts


@pytest.mark.parametrize("obj", CASES)
@pytest.mark.parametrize("seed", range(25))
def test_streams_exact_text_regardless_of_fragmentation(obj: dict[str, object], seed: int) -> None:
    raw = json.dumps(obj, ensure_ascii=seed % 2 == 0)  # exercise \\u escapes and raw unicode
    stream = StringFieldStream("text")
    got = "".join(stream.feed(p) for p in _split_randomly(raw, random.Random(seed)))
    assert got == obj["text"]
    assert stream.complete


def test_non_string_value_is_ignored() -> None:
    stream = StringFieldStream("text")
    assert stream.feed('{"text": 42, "other": "x"}') == ""
    assert not stream.complete


def test_incomplete_escape_is_held_back() -> None:
    stream = StringFieldStream("text")
    assert stream.feed('{"text": "a\\') == "a"
    assert stream.feed("u00") == ""
    assert stream.feed("e9b") == "éb"


def test_only_first_occurrence_streams() -> None:
    stream = StringFieldStream("text")
    assert stream.feed('{"text": "one", "text": "two"}') == "one"


def _delta(
    index: int, name: str | None = None, args: str = "", call_id: str | None = None
) -> dict[str, object]:
    fn: dict[str, str] = {"arguments": args}
    if name:
        fn["name"] = name
    d: dict[str, object] = {"index": index, "function": fn}
    if call_id:
        d["id"] = call_id
    return d


def test_assembler_streams_speak_and_completes_all_calls() -> None:
    asm = ToolCallAssembler({"speak": ("text",)})
    events = []
    events += asm.feed([_delta(0, "express", '{"emotion": "happy"}', "c0")])
    events += asm.feed([_delta(1, "speak", '{"text": "Hi ', "c1")])
    events += asm.feed([_delta(1, args='there."}')])
    events += asm.finish()
    assert ToolStarted(0, "express") in events
    assert ToolStarted(1, "speak") in events
    speech = "".join(e.text for e in events if isinstance(e, ToolTextDelta))
    assert speech == "Hi there."
    done = [e for e in events if isinstance(e, ToolCompleted)]
    assert [(d.name, d.arguments) for d in done] == [
        ("express", {"emotion": "happy"}),
        ("speak", {"text": "Hi there."}),
    ]
    assert done[1].call_id == "c1"


def test_assembler_reports_invalid_json_as_none() -> None:
    asm = ToolCallAssembler({})
    asm.feed([_delta(0, "express", '{"emotion": ')])
    (done,) = asm.finish()
    assert isinstance(done, ToolCompleted)
    assert done.arguments is None


def test_assembler_bounds_argument_size() -> None:
    asm = ToolCallAssembler({"speak": ("text",)}, max_argument_chars=20)
    asm.feed([_delta(0, "speak", '{"text": "short"}')])
    asm.feed([_delta(0, args="x" * 100)])
    (done,) = asm.finish()
    assert isinstance(done, ToolCompleted)
    assert len(done.raw_arguments) <= 20


def test_assembler_streams_several_fields() -> None:
    asm = ToolCallAssembler({"speak": ("emotion", "text")})
    events = asm.feed([_delta(0, "speak", '{"emotion": "hap')])
    events += asm.feed([_delta(0, args='py", "text": "Yay!"}')])
    by_field: dict[str, str] = {}
    for e in events:
        if isinstance(e, ToolTextDelta):
            by_field[e.field] = by_field.get(e.field, "") + e.text
    assert by_field == {"emotion": "happy", "text": "Yay!"}
