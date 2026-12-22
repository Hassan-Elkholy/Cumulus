"""Who said it: fuse the signals we have (ARCHITECTURE §3.1).

1. The adapter mapped the stream to a participant: use it.
   One other person in the call: it is them.
2. Otherwise, learn which display name goes with which audio stream from how
   often the platform's speaking indicator overlaps that stream's speech. Over a
   few turns this converges even when the indicator alone is noisy.
3. Otherwise, the indicator's majority during the utterance.

The result is a label with a confidence. It is never an identity (SECURITY_MODEL).
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass

UNKNOWN = "Someone"
MAX_STREAMS = 64


@dataclass(frozen=True, slots=True)
class Attribution:
    speaker: str
    confidence: float  # 0..1
    source: str  # "stream", "roster", "learned", "indicator", "voice", "none"


class SpeakerResolver:
    def __init__(self, history_s: float = 120.0) -> None:
        self._history_s = history_s
        # (time, names currently marked speaking), oldest first
        self._indicator: deque[tuple[float, tuple[str, ...]]] = deque()
        self._votes: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        self._participants: set[str] = set()

    def forget(self, stream_id: str) -> None:
        """A stream ended: drop what was learned about it."""
        self._votes.pop(stream_id, None)

    def participants(self, names: tuple[str, ...]) -> None:
        self._participants = set(names)

    def indicator(self, at: float, names: tuple[str, ...]) -> None:
        self._indicator.append((at, names))
        while self._indicator and at - self._indicator[0][0] > self._history_s:
            self._indicator.popleft()

    def resolve(
        self, stream_id: str, start: float, end: float, mapped: str | None = None
    ) -> Attribution:
        if mapped:
            return Attribution(mapped, 0.95, "stream")
        if len(self._participants) == 1:
            # One other person in the call: every voice from it is theirs.
            return Attribution(next(iter(self._participants)), 0.85, "roster")
        overlap = self._overlap(start, end)
        total = end - start
        # Predict from prior evidence only, then add this utterance's evidence.
        learned = self._learned(stream_id)
        if stream_id not in self._votes and len(self._votes) >= MAX_STREAMS:
            self._votes.pop(next(iter(self._votes)))  # bounded: forget the oldest stream
        for name, secs in overlap.items():
            self._votes[stream_id][name] += secs
        if learned is not None:
            return learned
        if overlap and total > 0:
            name, secs = max(overlap.items(), key=lambda kv: kv[1])
            share = secs / total
            if share >= 0.4:
                return Attribution(name, min(0.8, 0.4 + share * 0.4), "indicator")
        return Attribution(UNKNOWN, 0.0, "none")

    def _learned(self, stream_id: str) -> Attribution | None:
        votes = self._votes.get(stream_id)
        if not votes:
            return None
        ranked = sorted(votes.items(), key=lambda kv: kv[1], reverse=True)
        best, best_s = ranked[0]
        runner_s = ranked[1][1] if len(ranked) > 1 else 0.0
        present = not self._participants or best in self._participants
        # Need a few seconds of evidence and a clear margin over the runner-up.
        if present and best_s >= 3.0 and best_s >= 2.0 * runner_s:
            return Attribution(best, min(0.9, 0.6 + best_s / 60), "learned")
        return None

    def _overlap(self, start: float, end: float) -> dict[str, float]:
        """Seconds each name was marked speaking within [start, end]."""
        out: dict[str, float] = defaultdict(float)
        marks = list(self._indicator)
        for i, (t, names) in enumerate(marks):
            t_next = marks[i + 1][0] if i + 1 < len(marks) else end
            lo, hi = max(t, start), min(t_next, end)
            if hi > lo:
                for name in names:
                    out[name] += hi - lo
        return dict(out)
