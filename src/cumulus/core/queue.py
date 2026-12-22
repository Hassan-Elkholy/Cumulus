"""A bounded event queue that sheds load instead of growing (CONVENTIONS §3.7).

Under pressure it drops the oldest *droppable* item (audio), never control
events: losing 100 ms of audio is recoverable, losing `Left` is not.
"""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import AsyncIterator, Callable


class EventQueue[T]:
    def __init__(self, maxsize: int, droppable: Callable[[T], bool]) -> None:
        if maxsize < 2:
            raise ValueError("maxsize must be at least 2")
        self._max = maxsize
        self._droppable = droppable
        self._items: deque[T] = deque()
        self._ready = asyncio.Event()
        self._closed = False
        self.dropped = 0

    def put(self, item: T) -> None:
        if self._closed:
            return
        # When full, shed the oldest droppable item. A control event with nothing
        # droppable left is kept anyway: they are rare and small, and losing one
        # would desync the session.
        if len(self._items) >= self._max and not self._drop_one() and self._droppable(item):
            self.dropped += 1
            return
        self._items.append(item)
        self._ready.set()

    def _drop_one(self) -> bool:
        for i, existing in enumerate(self._items):
            if self._droppable(existing):
                del self._items[i]
                self.dropped += 1
                return True
        return False

    def close(self) -> None:
        """No more items; consumers finish the backlog and then stop."""
        self._closed = True
        self._ready.set()

    def __len__(self) -> int:
        return len(self._items)

    async def __aiter__(self) -> AsyncIterator[T]:
        while True:
            while self._items:
                yield self._items.popleft()
            if self._closed:
                return
            self._ready.clear()
            await self._ready.wait()
