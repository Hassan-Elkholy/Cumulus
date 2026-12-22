"""The avatar catalog: names of base states, emotions and tricks.

`catalog.json` is the single source of truth, read by both the Python core and
the TypeScript renderer, so the two can never disagree on a name.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import cache
from importlib import resources
from typing import Any


@dataclass(frozen=True, slots=True)
class Catalog:
    base_states: tuple[str, ...]
    emotions: tuple[str, ...]
    trick_durations_ms: dict[str, int]
    emotion_lease_default_ms: int
    emotion_lease_max_ms: int
    heartbeat_ms: int
    renderer_failsafe_ms: int
    palettes: tuple[str, ...]
    default_palette: str
    # Tricks that need the stage first: speech after their cue waits this long.
    trick_speak_after_ms: dict[str, int] = field(default_factory=dict)

    @property
    def tricks(self) -> tuple[str, ...]:
        return tuple(self.trick_durations_ms)

    def describe(self) -> dict[str, dict[str, str]]:
        """Name → description, for building tool schemas and prompts."""
        raw = _raw()
        return {
            "emotions": {k: v["description"] for k, v in raw["emotions"].items()},
            "tricks": {k: v["description"] for k, v in raw["tricks"].items()},
        }


@cache
def _raw() -> dict[str, Any]:
    text = resources.files(__package__).joinpath("catalog.json").read_text(encoding="utf-8")
    data: dict[str, Any] = json.loads(text)
    return data


@cache
def load_catalog() -> Catalog:
    raw = _raw()
    return Catalog(
        base_states=tuple(raw["base_states"]),
        emotions=tuple(raw["emotions"]),
        trick_durations_ms={k: int(v["duration_ms"]) for k, v in raw["tricks"].items()},
        emotion_lease_default_ms=int(raw["emotion_lease_ms"]["default"]),
        emotion_lease_max_ms=int(raw["emotion_lease_ms"]["max"]),
        heartbeat_ms=int(raw["heartbeat_ms"]),
        renderer_failsafe_ms=int(raw["renderer_failsafe_ms"]),
        palettes=tuple(raw["palettes"]),
        default_palette=str(raw["default_palette"]),
        trick_speak_after_ms={
            k: int(v["speak_after_ms"]) for k, v in raw["tricks"].items() if "speak_after_ms" in v
        },
    )
