"""Turn-taking report for one meeting, from the timing log (no words are read).

    uv run python scripts/turn_report.py STATE_DIR/decisions/20261110-<session>.timing.jsonl

Needs `diagnostics.decision_log: evidence` (or full). Prints, per meeting: how much
each anonymous voice talked, the gaps between one person stopping and the next
starting (the floor-transfer offsets humans leave), how often people overlap, and
how the persona's own turns went (latency to first word, spoke or not, cut off).
These numbers are what "when may it speak" rules get tuned against.
"""

from __future__ import annotations

import argparse
import itertools
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def _pct(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else float("nan")


def report(events: list[dict[str, Any]]) -> str:
    speech = sorted(
        (e for e in events if e.get("k") == "speech" and e.get("start", -1) >= 0),
        key=lambda e: e["start"],
    )
    turns = [e for e in events if e.get("k") == "turn"]
    persona = [e for e in events if e.get("k") == "persona"]
    cut = sum(1 for e in events if e.get("k") == "cut_off")
    out: list[str] = []
    if not speech:
        return "no speech recorded"
    span = speech[-1]["end"] - speech[0]["start"]
    out.append(f"meeting span {span / 60:.1f} min, {len(speech)} utterances, {cut} cut-offs")

    talk: dict[str, float] = defaultdict(float)
    count: Counter[str] = Counter()
    for e in speech:
        talk[e["voice"]] += e["end"] - e["start"]
        count[e["voice"]] += 1
    out.append("\nwho talked (anonymous voices):")
    for v, secs in sorted(talk.items(), key=lambda x: -x[1]):
        out.append(f"  {v:>4}: {secs / 60:5.1f} min in {count[v]} utterances")

    gaps: list[float] = []  # next speaker starts after the previous ended (+) or over (-)
    same: list[float] = []
    for a, b in itertools.pairwise(speech):
        d = b["start"] - a["end"]
        (same if a["voice"] == b["voice"] else gaps).append(d)
    if gaps:
        overl = [g for g in gaps if g < 0]
        out.append(
            f"\nfloor transfers ({len(gaps)}): median gap {statistics.median(gaps):+.2f}s, "
            f"p25 {_pct(gaps, 0.25):+.2f}s, p75 {_pct(gaps, 0.75):+.2f}s; "
            f"{len(overl)} overlaps ({100 * len(overl) / len(gaps):.0f}%)"
        )
        long_pauses = [g for g in gaps if g >= 2.0]
        out.append(f"  pauses of 2 s or more before someone else spoke: {len(long_pauses)}")
    if same:
        out.append(f"  same-speaker pauses: median {statistics.median(same):.2f}s")

    if turns:
        spoke = [t for t in turns if t.get("spoke")]
        first = [t["first_speech_ms"] for t in turns if t.get("first_speech_ms")]
        out.append(
            f"\npersona turns: {len(turns)} (spoke in {len(spoke)}, "
            f"stale {sum(bool(t.get('stale')) for t in turns)}, "
            f"cancelled {sum(bool(t.get('cancelled')) for t in turns)})"
        )
        if first:
            out.append(
                f"  first word after {statistics.median(first) / 1000:.1f}s median, "
                f"p90 {_pct(first, 0.9) / 1000:.1f}s"
            )
        why = Counter(str(t.get("why", ""))[:40] for t in turns)
        for w, n in why.most_common(6):
            out.append(f"  {n:3} x {w}")
    on = [e["t"] for e in persona if e.get("speaking")]
    off = [e["t"] for e in persona if not e.get("speaking")]
    if on and off:
        secs = sum(max(0.0, b - a) for a, b in zip(on, off, strict=False))
        out.append(f"  persona audio: {secs:.0f}s in {len(on)} stretches")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("timing", type=Path, nargs="+")
    args = ap.parse_args()
    for path in args.timing:
        events = []
        for line in path.read_text().splitlines():
            try:
                events.append(json.loads(line))
            except ValueError:
                continue
        print(f"# {path.name}\n{report(events)}\n")


if __name__ == "__main__":
    sys.exit(main())
