"""Split streaming text into speakable chunks as early as is natural.

TTS sounds best on whole sentences, but waiting for a full sentence costs
latency. The first chunk may therefore break at a clause boundary once it is
long enough. Later chunks wait for sentence ends.
"""

from __future__ import annotations

import re

_SENTENCE_END = re.compile(r"[.!?…]+[\"')\]]*\s")
_CLAUSE_END = re.compile(r"[,;:\u2014\u2013]\s")  # comma, semicolon, colon, em/en dash
# Abbreviations that end with a period but don't end a sentence.
_ABBREV = re.compile(r"\b(?:e\.g|i\.e|etc|vs|Mr|Mrs|Ms|Dr|St|approx|incl)\.$", re.IGNORECASE)


class SentenceChunker:
    def __init__(self, first_clause_min: int = 24, max_chars: int = 220) -> None:
        self._buf = ""
        self._first_clause_min = first_clause_min
        self._max = max_chars
        self._emitted = 0

    def feed(self, text: str) -> list[str]:
        self._buf += text
        out: list[str] = []
        while True:
            cut = self._find_cut()
            if cut is None:
                break
            chunk, self._buf = self._buf[:cut].strip(), self._buf[cut:]
            if chunk:
                out.append(chunk)
                self._emitted += 1
        return out

    def flush(self) -> list[str]:
        rest, self._buf = self._buf.strip(), ""
        return [rest] if rest else []

    def _find_cut(self) -> int | None:
        for m in _SENTENCE_END.finditer(self._buf):
            if _ABBREV.search(self._buf[: m.start() + 1]):
                continue
            return m.end()
        if self._emitted == 0 and len(self._buf) >= self._first_clause_min:
            clause = _CLAUSE_END.search(self._buf, self._first_clause_min - 2)
            if clause:
                return clause.end()
        if len(self._buf) > self._max:
            space = self._buf.rfind(" ", 0, self._max)
            return space + 1 if space > 0 else self._max
        return None
