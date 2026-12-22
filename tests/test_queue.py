from __future__ import annotations

import asyncio

import pytest

from cumulus.core.queue import EventQueue


def _q(size: int = 3) -> EventQueue[str]:
    return EventQueue(size, droppable=lambda s: s.startswith("audio"))


async def _drain(q: EventQueue[str]) -> list[str]:
    q.close()
    return [x async for x in q]


async def test_sheds_oldest_audio_not_control() -> None:
    q = _q()
    for item in ("audio1", "ctrl1", "audio2"):
        q.put(item)
    q.put("ctrl2")  # full: drops audio1
    q.put("audio3")  # full: drops audio2
    assert await _drain(q) == ["ctrl1", "ctrl2", "audio3"]
    assert q.dropped == 2


async def test_drops_new_audio_when_only_control_remains() -> None:
    q = _q(2)
    q.put("ctrl1")
    q.put("ctrl2")
    q.put("audio1")
    q.put("ctrl3")  # kept even beyond the bound
    assert await _drain(q) == ["ctrl1", "ctrl2", "ctrl3"]
    assert q.dropped == 1


async def test_consumer_wakes_and_stops_on_close() -> None:
    q = _q()
    got: list[str] = []

    async def consume() -> None:
        got.extend([x async for x in q])

    task = asyncio.create_task(consume())
    await asyncio.sleep(0)
    q.put("ctrl")
    await asyncio.sleep(0)
    q.close()
    q.put("ignored after close")
    await asyncio.wait_for(task, 1)
    assert got == ["ctrl"]


def test_rejects_tiny_bounds() -> None:
    with pytest.raises(ValueError, match="at least 2"):
        _q(1)
