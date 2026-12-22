"""Weekly join schedules ("weekdays 09:58 Europe/Brussels → join the scrum room").

Entries from the config file are fixed. Entries added at runtime are persisted
to the state directory (owner-only file, atomic writes) and survive restarts.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
from collections.abc import Awaitable, Callable
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import TypeAdapter, ValidationError

from cumulus.config.settings import ScheduleEntry
from cumulus.core.clock import Clock
from cumulus.core.log import event

log = logging.getLogger(__name__)

DAYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")
MAX_ENTRIES = 50
_entries_adapter: TypeAdapter[list[ScheduleEntry]] = TypeAdapter(list[ScheduleEntry])

Fire = Callable[[ScheduleEntry], Awaitable[None]]


class ScheduleError(ValueError):
    pass


def next_fire(entry: ScheduleEntry, after: datetime) -> datetime:
    """The first matching moment strictly after `after` (timezone-aware)."""
    try:
        tz = ZoneInfo(entry.tz)
    except ZoneInfoNotFoundError as exc:
        raise ScheduleError(f"unknown timezone {entry.tz!r}") from exc
    hh, mm = (int(x) for x in entry.time.split(":"))
    local = after.astimezone(tz)
    for offset in range(8):
        day = local.date() + timedelta(days=offset)
        if DAYS[day.weekday()] not in entry.days:
            continue
        candidate = datetime(day.year, day.month, day.day, hh, mm, tzinfo=tz)
        if candidate > local:
            return candidate
    raise ScheduleError(f"schedule {entry.name!r} has no days")


class Scheduler:
    def __init__(
        self,
        clock: Clock,
        fixed: tuple[ScheduleEntry, ...],
        state_file: Path,
        fire: Fire,
    ) -> None:
        self._clock = clock
        self._fixed = {e.name: e for e in fixed}
        self._file = state_file
        self._fire = fire
        self._dynamic: dict[str, ScheduleEntry] = self._load()
        self._wake = asyncio.Event()

    def entries(self) -> list[ScheduleEntry]:
        return [*self._fixed.values(), *self._dynamic.values()]

    def add(self, entry: ScheduleEntry) -> None:
        next_fire(entry, self._clock.now())  # validates timezone and days
        if entry.name in self._fixed:
            raise ScheduleError("a schedule with that name is defined in the config file")
        if len(self._dynamic) >= MAX_ENTRIES and entry.name not in self._dynamic:
            raise ScheduleError("too many schedules")
        self._dynamic[entry.name] = entry
        self._save()
        self._wake.set()

    def remove(self, name: str) -> bool:
        if name in self._fixed:
            raise ScheduleError("schedules from the config file can't be removed at runtime")
        removed = self._dynamic.pop(name, None) is not None
        if removed:
            self._save()
            self._wake.set()
        return removed

    async def run(self) -> None:
        last = self._clock.now()
        while True:
            now = self._clock.now()
            due = sorted(
                ((next_fire(e, last), e) for e in self.entries()), key=lambda pair: pair[0]
            )
            for when, entry in due:
                if when <= now:
                    event(log, "schedule firing", schedule=entry.name)
                    try:
                        await self._fire(entry)
                    except Exception as exc:
                        event(log, "scheduled join failed", logging.WARNING, error=repr(exc))
            last = now
            upcoming = [w for w, _ in due if w > now]
            wait_s = min([60.0, *[(w - now).total_seconds() for w in upcoming]])
            self._wake.clear()
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._wake.wait(), timeout=max(0.05, wait_s))

    def _load(self) -> dict[str, ScheduleEntry]:
        if not self._file.exists():
            return {}
        try:
            entries = _entries_adapter.validate_json(self._file.read_bytes())
        except ValidationError:
            event(log, "ignoring invalid schedules file", logging.WARNING, path=str(self._file))
            return {}
        return {e.name: e for e in entries}

    def _save(self) -> None:
        self._file.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        tmp = self._file.with_suffix(".tmp")
        data = json.dumps([e.model_dump() for e in self._dynamic.values()], indent=2)
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(data)
        tmp.replace(self._file)
