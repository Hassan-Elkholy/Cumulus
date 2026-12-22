"""The meeting transcript: the window the brain sees, and the full record.

Rendering is append-only, and trimming drops a large block at once instead of
one line per turn. The rendered prefix therefore stays byte-identical across
turns, and the inference server's prefix cache keeps hitting (ADR-0008).

The window is sized to hold a whole meeting (an hour of talk is a few hundred
lines), so the brain normally sees everything. The record keeps every line
regardless, for the control panel and for notes after the meeting.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

MAX_RECORD_LINES = 5000  # several hours of meeting; beyond this, the oldest go


@dataclass(frozen=True, slots=True)
class Line:
    at: datetime
    speaker: str  # display label; NOT an identity claim
    text: str
    is_self: bool = False
    # The persona's own line when it was cut off: what it had planned to say next.
    # The brain sees it (so no context is lost); transcripts and notes don't.
    unsaid: str = ""


class Transcript:
    def __init__(self, max_lines: int = 600, max_line_chars: int = 600) -> None:
        if max_lines < 2:
            raise ValueError("max_lines must be at least 2")
        self._max_lines = max_lines
        self._max_line_chars = max_line_chars
        self._lines: list[Line] = []
        self._record: list[Line] = []
        self._recorded = 0  # lines ever added, so readers can ask for "since n"

    def add(self, line: Line) -> Line | None:
        """Keep a line (normalized and capped); returns what was kept."""
        text = " ".join(line.text.split())
        if not text:
            return None
        if len(text) > self._max_line_chars:
            text = text[: self._max_line_chars - 1] + "…"
        kept = Line(line.at, line.speaker, text, line.is_self)
        self._lines.append(kept)
        self._record.append(kept)
        self._recorded += 1
        if len(self._record) > MAX_RECORD_LINES:
            del self._record[: len(self._record) - MAX_RECORD_LINES]
        if len(self._lines) > self._max_lines:
            # Drop the oldest half in one go: one cache miss per half-window, not per turn.
            del self._lines[: len(self._lines) - self._max_lines // 2]
        return kept

    def revise(self, old: Line, text: str, unsaid: str = "") -> None:
        """Replace a kept line's text (the persona was cut off mid-sentence)."""
        cap = self._max_line_chars
        new = Line(
            old.at,
            old.speaker,
            " ".join(text.split())[:cap],
            old.is_self,
            " ".join(unsaid.split())[:cap],
        )
        for lines in (self._lines, self._record):
            for i in range(len(lines) - 1, -1, -1):
                if lines[i] is old:
                    lines[i] = new
                    break

    def lines(self) -> tuple[Line, ...]:
        return tuple(self._lines)

    def record(self, since: int = 0) -> tuple[int, tuple[Line, ...]]:
        """Every line kept since line number `since`, and the next number to ask for."""
        first = self._recorded - len(self._record)
        start = max(since, first) - first
        return self._recorded, tuple(self._record[start:])

    def last_self_index(self) -> int | None:
        for i in range(len(self._lines) - 1, -1, -1):
            if self._lines[i].is_self:
                return i
        return None

    def render(self, self_name: str) -> str:
        def said(ln: Line) -> str:
            if not ln.unsaid:
                return ln.text
            return f'{ln.text} (you were interrupted; still unsaid: "{ln.unsaid}")'

        return "\n".join(
            f"[{ln.at:%H:%M:%S}] {self_name + ' (you)' if ln.is_self else ln.speaker}: {said(ln)}"
            for ln in self._lines
        )
