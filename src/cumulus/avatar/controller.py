"""Authoritative avatar state: derived base state plus leased overlays.

Nothing here can get stuck (ADR-0005):
- The base state is derived from pipeline *facts* (playing, thinking, someone
  speaking). Every fact carries a maximum lifetime, so a component that forgets
  to clear one cannot pin the avatar.
- Emotions are leases with a capped TTL; tricks are one-shot with a fixed duration.
- Snapshots are complete and idempotent and are re-sent as a heartbeat, so a lost
  message is repaired by the next one.
"""

from __future__ import annotations

import logging
import re
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from cumulus.core.clock import Clock
from cumulus.core.log import event
from cumulus.protocol.catalog import Catalog

log = logging.getLogger(__name__)

TICK_S = 0.1

# Upper bounds on how long a fact may stay true without being re-asserted.
FACT_MAX_S = {"playing": 90.0, "thinking": 45.0, "listening": 30.0, "raised": 30.0}

# Tricks asked for while one plays wait their turn, up to this many.
MAX_PENDING_TRICKS = 4

# Names models reach for that aren't in the catalog, mapped to the closest one
# (keys are lowercase letters only; see `normalize`).
TRICK_ALIASES = {
    "spin": "twirl", "turn": "twirl", "hop": "bounce", "jump": "bounce",
    "dance": "wiggle", "shimmy": "wiggle", "headtilt": "tilt", "tilthead": "tilt",
    "yes": "nod", "no": "shake", "glitter": "sparkle", "sparkles": "sparkle",
    "shine": "sparkle", "lightning": "zap", "flash": "zap", "inflate": "puff",
    "hide": "peek", "hello": "wave", "hi": "wave", "greet": "wave",
}  # fmt: skip
EMOTION_ALIASES = {
    "playful": "happy", "joyful": "happy", "cheerful": "happy", "glad": "happy",
    "amused": "laughing", "thinking": "curious", "thoughtful": "curious",
    "interested": "curious", "nervous": "worried", "anxious": "worried",
    "shocked": "surprised", "embarrassed": "shy", "tired": "sleepy",
    "focused": "determined", "upset": "sad",
}  # fmt: skip


def normalize(name: str) -> str:
    return re.sub(r"[^a-z]", "", name.lower())


@dataclass(frozen=True, slots=True)
class AvatarSnapshot:
    seq: int
    base: str
    emotion: str
    emotion_ttl_ms: int
    trick: str | None
    trick_seq: int
    trick_remaining_ms: int

    def visible_key(self) -> tuple[str, str, str | None, int]:
        """The fields whose change must be published immediately."""
        return (self.base, self.emotion, self.trick, self.trick_seq)

    def to_message(self) -> dict[str, object]:
        return {
            "t": "avatar",
            "seq": self.seq,
            "base": self.base,
            "emotion": self.emotion,
            "emotion_ttl_ms": self.emotion_ttl_ms,
            "trick": self.trick,
            "trick_seq": self.trick_seq,
            "trick_remaining_ms": self.trick_remaining_ms,
        }


Publish = Callable[[AvatarSnapshot], Awaitable[None]]


class AvatarController:
    def __init__(self, clock: Clock, catalog: Catalog, publish: Publish) -> None:
        self._clock = clock
        self._catalog = catalog
        self._publish = publish
        self._facts: dict[str, float] = {}  # fact -> expiry (monotonic)
        self._emotion = "neutral"
        self._emotion_until = 0.0
        self._trick: str | None = None
        self._trick_until = 0.0
        self._trick_seq = 0
        self._pending: deque[str] = deque()
        self._seq = 0
        self._last_key: tuple[str, str, str | None, int] | None = None
        self._last_sent = float("-inf")

    # -- inputs ---------------------------------------------------------------

    def set_fact(self, name: str, value: bool) -> None:
        """Assert or clear a pipeline fact (`playing`, `thinking`, `listening`)."""
        if name not in FACT_MAX_S:
            raise ValueError(f"unknown avatar fact {name!r}")
        if value:
            self._facts[name] = self._clock.monotonic() + FACT_MAX_S[name]
        else:
            self._facts.pop(name, None)

    def resolve_emotion(self, name: str) -> str | None:
        key = normalize(name)
        key = EMOTION_ALIASES.get(key, key)
        return key if key in self._catalog.emotions else None

    def resolve_trick(self, name: str) -> str | None:
        key = normalize(name)
        key = TRICK_ALIASES.get(key, key)
        return key if key in self._catalog.trick_durations_ms else None

    def express(
        self, emotion: str | None = None, trick: str | None = None, ttl_ms: int | None = None
    ) -> tuple[bool, bool]:
        """Apply an emotion lease and/or start a trick. Close names are mapped
        (`spin` → `twirl`); unknown ones are ignored. A trick asked for while
        another plays starts when that one ends.

        Returns (emotion_applied, trick_applied) so callers can tell the model.
        """
        now = self._clock.monotonic()
        emotion_ok = trick_ok = False
        if emotion is not None:
            known = self.resolve_emotion(emotion)
            if known is not None:
                ttl = ttl_ms if ttl_ms is not None else self._catalog.emotion_lease_default_ms
                ttl = max(0, min(ttl, self._catalog.emotion_lease_max_ms))
                self._emotion = known
                self._emotion_until = now + ttl / 1000
                emotion_ok = True
            else:
                event(log, "unknown emotion ignored", logging.WARNING, emotion=emotion[:40])
        if trick is not None:
            self._expire(now)  # a trick that just ended hands over to the queue first
            known = self.resolve_trick(trick)
            if known is None:
                event(log, "unknown trick ignored", logging.WARNING, trick=trick[:40])
            elif self._trick is not None:
                if len(self._pending) < MAX_PENDING_TRICKS:
                    self._pending.append(known)
                    trick_ok = True
            else:
                self._start_trick(known, now)
                trick_ok = True
        return emotion_ok, trick_ok

    def _start_trick(self, trick: str, now: float) -> None:
        self._trick = trick
        self._trick_until = now + self._catalog.trick_durations_ms[trick] / 1000
        self._trick_seq += 1

    def calm(self) -> None:
        """Drop all overlays at once (e.g. when leaving a meeting)."""
        self._emotion, self._emotion_until = "neutral", 0.0
        self._trick, self._trick_until = None, 0.0
        self._pending.clear()

    # -- state ----------------------------------------------------------------

    def snapshot(self) -> AvatarSnapshot:
        now = self._clock.monotonic()
        self._expire(now)
        if self._fact("playing"):
            base = "speaking"
        elif self._fact("thinking"):
            base = "thinking"
        elif self._fact("raised"):
            base = "raised"  # a hand up stays up while others talk
        elif self._fact("listening"):
            base = "listening"
        else:
            base = "idle"
        emotion_ttl = max(0, round((self._emotion_until - now) * 1000))
        trick_left = max(0, round((self._trick_until - now) * 1000)) if self._trick else 0
        return AvatarSnapshot(
            seq=self._seq,
            base=base,
            emotion=self._emotion,
            emotion_ttl_ms=emotion_ttl if self._emotion != "neutral" else 0,
            trick=self._trick,
            trick_seq=self._trick_seq,
            trick_remaining_ms=trick_left,
        )

    def _fact(self, name: str) -> bool:
        return name in self._facts

    def _expire(self, now: float) -> None:
        for name, until in list(self._facts.items()):
            if now >= until:
                del self._facts[name]
                event(log, "avatar fact expired without being cleared", logging.WARNING, fact=name)
        if self._emotion != "neutral" and now >= self._emotion_until:
            self._emotion = "neutral"
        if self._trick is not None and now >= self._trick_until:
            self._trick = None
            if self._pending:
                self._start_trick(self._pending.popleft(), now)

    # -- loop -----------------------------------------------------------------

    async def tick(self) -> None:
        """Publish if something visible changed or the heartbeat is due."""
        snap = self.snapshot()
        now = self._clock.monotonic()
        heartbeat_due = (now - self._last_sent) * 1000 >= self._catalog.heartbeat_ms
        if snap.visible_key() != self._last_key or heartbeat_due:
            self._seq += 1
            snap = self.snapshot()
            self._last_key = snap.visible_key()
            self._last_sent = now
            await self._publish(snap)

    async def run(self) -> None:
        while True:
            await self.tick()
            await self._clock.sleep(TICK_S)
