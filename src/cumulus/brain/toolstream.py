"""Incremental parsing of streamed tool calls.

OpenAI-compatible servers stream a tool call's JSON arguments in arbitrary
fragments. Speech must start before the call completes (ADR-0004), so
`StringFieldStream` decodes one string field (`speak.text`) character by
character as fragments arrive, without waiting for valid JSON.
`ToolCallAssembler` groups deltas by call index and emits typed events.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any

_ESCAPES = {'"': '"', "\\": "\\", "/": "/", "b": "\b", "f": "\f", "n": "\n", "r": "\r", "t": "\t"}
_WS = " \t\r\n"
_REPLACEMENT = chr(0xFFFD)  # U+FFFD, for invalid \u escapes


class _S(Enum):
    OUTSIDE = auto()
    KEY = auto()
    AFTER_KEY = auto()
    AFTER_COLON = auto()
    VALUE = auto()
    SKIP_STRING = auto()


class StringFieldStream:
    """Decode the string value of one top-level key from a growing JSON object.

    `feed()` returns only the newly decoded characters. Characters are never
    emitted twice, and an escape sequence split across fragments is held back
    until complete. Non-string values for the key are ignored.
    """

    def __init__(self, key: str) -> None:
        self._key = key
        self._buf = ""
        self._pos = 0
        self._state = _S.OUTSIDE
        self._depth = 0
        self._expect_key = False
        self._key_raw: list[str] = []
        self._current_key: str | None = None
        self._escape_pending = False  # inside SKIP_STRING/KEY: previous char was a backslash
        self.complete = False

    def feed(self, fragment: str) -> str:
        self._buf += fragment
        out: list[str] = []
        buf = self._buf
        i = self._pos
        n = len(buf)
        while i < n:
            ch = buf[i]
            st = self._state
            if st is _S.VALUE:
                if ch == '"':
                    self._state = _S.OUTSIDE
                    self.complete = True
                    i += 1
                elif ch == "\\":
                    decoded, consumed = _decode_escape(buf, i)
                    if consumed == 0:
                        break  # incomplete escape: wait for more input
                    out.append(decoded)
                    i += consumed
                else:
                    out.append(ch)
                    i += 1
                continue
            if st in (_S.KEY, _S.SKIP_STRING):
                if self._escape_pending:
                    self._escape_pending = False
                    if st is _S.KEY:
                        self._key_raw.append(ch)
                elif ch == "\\":
                    self._escape_pending = True
                    if st is _S.KEY:
                        self._key_raw.append(ch)
                elif ch == '"':
                    if st is _S.KEY:
                        self._current_key = _json_string("".join(self._key_raw))
                        self._key_raw.clear()
                        self._state = _S.AFTER_KEY
                    else:
                        self._state = _S.OUTSIDE
                elif st is _S.KEY:
                    self._key_raw.append(ch)
                i += 1
                continue
            if st is _S.AFTER_KEY:
                if ch == ":":
                    self._state = _S.AFTER_COLON
                elif ch not in _WS:
                    self._state = _S.OUTSIDE  # malformed; resync on structure
                    continue
                i += 1
                continue
            if st is _S.AFTER_COLON:
                if ch in _WS:
                    i += 1
                    continue
                if ch == '"':
                    is_target = self._depth == 1 and self._current_key == self._key
                    self._state = _S.VALUE if is_target and not self.complete else _S.SKIP_STRING
                    i += 1
                    continue
                self._state = _S.OUTSIDE  # non-string value: let OUTSIDE track structure
                continue
            # OUTSIDE
            if ch in "{[":
                self._depth += 1
                self._expect_key = ch == "{" and self._depth == 1
            elif ch in "}]":
                self._depth -= 1
            elif ch == ",":
                self._expect_key = self._depth == 1
            elif ch == '"':
                if self._depth == 1 and self._expect_key:
                    self._state = _S.KEY
                    self._expect_key = False
                else:
                    self._state = _S.SKIP_STRING
            i += 1
        self._pos = i
        return "".join(out)


def _decode_escape(buf: str, i: int) -> tuple[str, int]:
    """Decode the escape at buf[i]. Returns (text, chars consumed), or consumed=0 if incomplete."""
    if i + 1 >= len(buf):
        return "", 0
    kind = buf[i + 1]
    if kind in _ESCAPES:
        return _ESCAPES[kind], 2
    if kind != "u":
        return kind, 2  # invalid escape: keep the character, drop the backslash
    if i + 6 > len(buf):
        return "", 0
    code = _hex4(buf[i + 2 : i + 6])
    if code is None:
        return _REPLACEMENT, 6
    if 0xD800 <= code <= 0xDBFF:  # high surrogate: needs its low half
        if i + 12 > len(buf):
            return "", 0
        if buf[i + 6 : i + 8] == "\\u":
            low = _hex4(buf[i + 8 : i + 12])
            if low is not None and 0xDC00 <= low <= 0xDFFF:
                return chr(0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00)), 12
        return _REPLACEMENT, 6
    if 0xDC00 <= code <= 0xDFFF:
        return _REPLACEMENT, 6
    return chr(code), 6


def _hex4(s: str) -> int | None:
    try:
        return int(s, 16) if len(s) == 4 else None
    except ValueError:
        return None


def _json_string(raw: str) -> str | None:
    try:
        value = json.loads(f'"{raw}"')
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, str) else None


# -- assembling OpenAI tool-call deltas ----------------------------------------


@dataclass(frozen=True, slots=True)
class ToolStarted:
    index: int
    name: str


@dataclass(frozen=True, slots=True)
class ToolTextDelta:
    """New characters of a streaming string argument (e.g. `speak.text`)."""

    index: int
    name: str
    text: str
    field: str = "text"


@dataclass(frozen=True, slots=True)
class ToolCompleted:
    index: int
    name: str
    call_id: str | None
    arguments: dict[str, Any] | None  # None if the arguments were not a valid JSON object
    raw_arguments: str


ToolEvent = ToolStarted | ToolTextDelta | ToolCompleted


@dataclass(slots=True)
class _Call:
    name: str = ""
    call_id: str | None = None
    args: list[str] = field(default_factory=list)
    streams: dict[str, StringFieldStream] = field(default_factory=dict)
    started: bool = False


class ToolCallAssembler:
    """Turns streamed `delta.tool_calls` entries into `ToolEvent`s.

    `streaming_fields` maps tool name → arguments whose string values should be
    emitted incrementally as `ToolTextDelta`.
    """

    def __init__(
        self, streaming_fields: dict[str, tuple[str, ...]], max_argument_chars: int = 8000
    ) -> None:
        self._streaming = streaming_fields
        self._max = max_argument_chars
        self._calls: dict[int, _Call] = {}

    def feed(self, delta_tool_calls: list[dict[str, Any]]) -> list[ToolEvent]:
        events: list[ToolEvent] = []
        for tc in delta_tool_calls:
            index = int(tc.get("index", 0))
            call = self._calls.setdefault(index, _Call())
            if tc.get("id"):
                call.call_id = str(tc["id"])
            fn = tc.get("function") or {}
            if fn.get("name"):
                call.name += str(fn["name"])
            fragment = fn.get("arguments") or ""
            if call.name and not call.started:
                call.started = True
                events.append(ToolStarted(index, call.name))
                call.streams = {k: StringFieldStream(k) for k in self._streaming.get(call.name, ())}
                # Replay arguments that arrived before the name was known.
                early = "".join(call.args)
                if early:
                    events.extend(self._feed_streams(index, call, early))
            if fragment:
                if sum(map(len, call.args)) + len(fragment) > self._max:
                    continue  # bounded: ignore runaway arguments
                call.args.append(fragment)
                events.extend(self._feed_streams(index, call, fragment))
        return events

    @staticmethod
    def _feed_streams(index: int, call: _Call, fragment: str) -> list[ToolEvent]:
        out: list[ToolEvent] = []
        for key, stream in call.streams.items():
            text = stream.feed(fragment)
            if text:
                out.append(ToolTextDelta(index, call.name, text, key))
        return out

    def finish(self) -> list[ToolEvent]:
        """Call once the stream ends: emits `ToolCompleted` for every call, in index order."""
        done: list[ToolEvent] = []
        for index in sorted(self._calls):
            call = self._calls[index]
            raw = "".join(call.args)
            parsed: dict[str, Any] | None
            try:
                value = json.loads(raw) if raw.strip() else {}
                parsed = value if isinstance(value, dict) else None
            except json.JSONDecodeError:
                parsed = None
            done.append(ToolCompleted(index, call.name, call.call_id, parsed, raw))
        self._calls.clear()
        return done
