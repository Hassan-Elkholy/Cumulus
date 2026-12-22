"""Animation cues inside spoken text: "Watch this {twirl} ta-da {sparkle}".

The brain marks where a trick or emotion should happen, in braces, right in
the words of `speak`. `CueParser` splits the streaming text into words to say
and cues to fire, even when a cue arrives split across deltas. Braces never
reach the voice: an unclosed or overlong cue is dropped as text.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass

MAX_CUE_CHARS = 24


@dataclass(frozen=True, slots=True)
class Cue:
    name: str


class CueParser:
    def __init__(self) -> None:
        self._cue: str | None = None  # inside braces: the name so far

    def feed(self, text: str) -> list[str | Cue]:
        out: list[str | Cue] = []
        words = ""
        for ch in text:
            if self._cue is None:
                if ch == "{":
                    self._cue = ""
                elif ch != "}":
                    words += ch
                continue
            if ch == "}":
                if words:
                    out.append(words)
                    words = ""
                if self._cue.strip():
                    out.append(Cue(self._cue.strip()))
                self._cue = None
            elif ch == "{":
                self._cue = ""  # a new cue starts; the unclosed one is dropped
            elif len(self._cue) >= MAX_CUE_CHARS:
                self._cue = None  # not a cue after all: drop what was held
                words += ch
            else:
                self._cue += ch
        if words:
            out.append(words)
        return out

    def flush(self) -> None:
        self._cue = None  # an unclosed cue at the end is dropped


def speakable(text: str) -> str:
    """Drop what a voice can't say: emoji and pictographs (Unicode "So"), their
    skin-tone modifiers ("Sk"), joiners ("Cf"), variation selectors, markdown marks."""
    return "".join(
        ch
        for ch in text
        if ch not in "*#`~"
        and not "\ufe00" <= ch <= "\ufe0f"
        and unicodedata.category(ch) not in ("So", "Sk", "Cs", "Cf")
    )


def strip_cues(text: str) -> str:
    """The words alone, for anything that must not see cues."""
    return " ".join("".join(p for p in CueParser().feed(text) if isinstance(p, str)).split())
