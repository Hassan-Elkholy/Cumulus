from __future__ import annotations

import pytest

from cumulus.avatar.controller import FACT_MAX_S, AvatarController, AvatarSnapshot
from cumulus.core.clock import FakeClock
from cumulus.protocol.catalog import load_catalog


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def sent() -> list[AvatarSnapshot]:
    return []


@pytest.fixture
def ctl(clock: FakeClock, sent: list[AvatarSnapshot]) -> AvatarController:
    async def publish(s: AvatarSnapshot) -> None:
        sent.append(s)

    return AvatarController(clock, load_catalog(), publish)


def test_base_state_priority(ctl: AvatarController) -> None:
    assert ctl.snapshot().base == "idle"
    ctl.set_fact("listening", True)
    assert ctl.snapshot().base == "listening"
    ctl.set_fact("thinking", True)
    assert ctl.snapshot().base == "thinking"
    ctl.set_fact("playing", True)
    assert ctl.snapshot().base == "speaking"
    ctl.set_fact("playing", False)
    ctl.set_fact("thinking", False)
    assert ctl.snapshot().base == "listening"


async def test_emotion_lease_expires_to_neutral(ctl: AvatarController, clock: FakeClock) -> None:
    ctl.express(emotion="happy", ttl_ms=3000)
    assert ctl.snapshot().emotion == "happy"
    await clock.advance(2.9)
    assert ctl.snapshot().emotion == "happy"
    await clock.advance(0.2)
    assert ctl.snapshot().emotion == "neutral"


def test_emotion_ttl_is_capped(ctl: AvatarController) -> None:
    ctl.express(emotion="excited", ttl_ms=10**9)
    assert ctl.snapshot().emotion_ttl_ms <= load_catalog().emotion_lease_max_ms


async def test_trick_is_one_shot(ctl: AvatarController, clock: FakeClock) -> None:
    _, ok = ctl.express(trick="twirl")
    assert ok
    snap = ctl.snapshot()
    assert snap.trick == "twirl"
    assert snap.trick_seq == 1
    await clock.advance(load_catalog().trick_durations_ms["twirl"] / 1000 + 0.01)
    assert ctl.snapshot().trick is None


async def test_tricks_queue_instead_of_cutting_each_other_off(
    ctl: AvatarController, clock: FakeClock
) -> None:
    durations = load_catalog().trick_durations_ms
    for trick in ("twirl", "sparkle", "rainbow"):
        assert ctl.express(trick=trick) == (False, True)
    seen = []
    for _ in range(80):
        trick = ctl.snapshot().trick
        if trick and (not seen or seen[-1] != trick):
            seen.append(trick)
        await clock.advance(0.1)
    assert seen == ["twirl", "sparkle", "rainbow"]
    assert sum(durations[t] for t in seen) / 1000 < 8
    assert ctl.snapshot().trick is None


async def test_a_new_trick_never_jumps_the_queue(ctl: AvatarController, clock: FakeClock) -> None:
    durations = load_catalog().trick_durations_ms
    ctl.express(trick="wave")
    ctl.express(trick="twirl")  # queued behind the wave
    # The wave ends and, before any tick, the next cue arrives.
    await clock.advance(durations["wave"] / 1000 + 0.01)
    ctl.express(trick="rainbow")
    assert ctl.snapshot().trick == "twirl"


def test_close_names_map_to_catalog_entries(ctl: AvatarController) -> None:
    assert ctl.express(emotion="Playful", trick="spin") == (True, True)
    snap = ctl.snapshot()
    assert (snap.emotion, snap.trick) == ("happy", "twirl")
    assert ctl.resolve_trick("head-tilt") == "tilt"


def test_unknown_names_are_ignored(ctl: AvatarController) -> None:
    assert ctl.express(emotion="furious", trick="backflip") == (False, False)
    snap = ctl.snapshot()
    assert (snap.emotion, snap.trick) == ("neutral", None)


@pytest.mark.parametrize("fact", sorted(FACT_MAX_S))
async def test_forgotten_facts_expire(ctl: AvatarController, clock: FakeClock, fact: str) -> None:
    ctl.set_fact(fact, True)
    assert ctl.snapshot().base != "idle"
    await clock.advance(FACT_MAX_S[fact] + 0.01)
    assert ctl.snapshot().base == "idle"


def test_unknown_fact_is_a_programming_error(ctl: AvatarController) -> None:
    with pytest.raises(ValueError, match="unknown avatar fact"):
        ctl.set_fact("dancing", True)


async def test_publishes_on_change_and_heartbeat(
    ctl: AvatarController, clock: FakeClock, sent: list[AvatarSnapshot]
) -> None:
    await ctl.tick()
    assert len(sent) == 1
    await ctl.tick()
    assert len(sent) == 1, "no change and heartbeat not due: nothing sent"
    ctl.express(emotion="curious")
    await ctl.tick()
    assert len(sent) == 2
    assert sent[-1].emotion == "curious"
    await clock.advance(load_catalog().heartbeat_ms / 1000)
    await ctl.tick()
    assert len(sent) == 3, "heartbeat re-sends the full snapshot"
    assert [s.seq for s in sent] == [1, 2, 3]


def test_calm_clears_overlays(ctl: AvatarController) -> None:
    ctl.express(emotion="sad", trick="puff")
    ctl.calm()
    snap = ctl.snapshot()
    assert (snap.emotion, snap.trick) == ("neutral", None)
