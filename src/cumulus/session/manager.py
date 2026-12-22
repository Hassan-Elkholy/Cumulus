"""Starts, tracks and stops sessions. The control plane talks only to this.

The manager validates every join request before a browser goes anywhere:
known platform, URL on that platform's host allowlist (a logged-in browser
must never be steered to arbitrary sites), and a cap on concurrent sessions.
"""

from __future__ import annotations

import asyncio
import fnmatch
import functools
import logging
import secrets
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal
from urllib.parse import urlsplit

from cumulus.adapters.base import MeetingAdapter, MeetingTarget
from cumulus.agentlink.link import DelegationResult
from cumulus.config.settings import (
    BrainSettings,
    HomeSettings,
    InterruptionSettings,
    PlatformSettings,
    PresencePolicy,
)
from cumulus.core.log import event
from cumulus.session.archive import ArchivedSession, ArchiveStore
from cumulus.session.session import Session, SessionConfig, SessionServices, State

log = logging.getLogger(__name__)

Mode = Literal["meeting", "resident"]
MAX_URL_CHARS = 2000
HISTORY = 20
ARCHIVE_EVERY_S = 20.0
# The next scheduled meeting starts while it is still in one (a scrum running over):
# it stays while someone talks to it, else at most HANDOFF_GRACE_S, and leaves as
# soon as the room empties (HANDOFF_EMPTY_S).
HANDOFF_GRACE_S = 600.0
HANDOFF_ENGAGED_S = 120.0
HANDOFF_EMPTY_S = 15.0
HANDOFF_CHECK_S = 5.0
KEEP_ENDED = 10  # ended sessions whose transcript and notes stay available
HOME_CHECK_S = 15.0
HOME_MAX_BACKOFF_S = 600.0
JOIN_WAIT_S = 120.0


class ManagerError(ValueError):
    """A request the manager refuses. The message is safe to show to the caller."""


@dataclass(frozen=True, slots=True)
class ManagerConfig:
    platforms: dict[str, PlatformSettings]
    presence: PresencePolicy
    brain: BrainSettings
    max_sessions: int
    display_name: str
    default_eagerness: float
    interruptions: InterruptionSettings = field(default_factory=InterruptionSettings)
    home: HomeSettings | None = None
    archive: ArchiveStore | None = None  # ended meetings kept on disk across restarts


AdapterFactory = Callable[[str], MeetingAdapter]


def check_url(url: str, allowed_hosts: tuple[str, ...]) -> None:
    if len(url) > MAX_URL_CHARS:
        raise ManagerError("url too long")
    parts = urlsplit(url)
    host = (parts.hostname or "").lower()
    local = host in {"127.0.0.1", "localhost", "::1"}
    if parts.scheme != "https" and not (parts.scheme == "http" and local):
        raise ManagerError("url must be https (http only for localhost)")
    if parts.username or parts.password:
        raise ManagerError("url must not contain credentials")
    if not host or not any(fnmatch.fnmatchcase(host, pat.lower()) for pat in allowed_hosts):
        raise ManagerError("url host is not allowed for this platform")


def same_meeting_key(url: str) -> str:
    """Comparable form of a meeting URL (case-insensitive host, no fragment or trailing slash)."""
    parts = urlsplit(url)
    path = parts.path.rstrip("/") or "/"
    query = f"?{parts.query}" if parts.query else ""
    return f"{parts.scheme.lower()}://{(parts.netloc or '').lower()}{path}{query}"


@dataclass(frozen=True, slots=True)
class _Next:
    platform: str
    url: str
    mode: Mode
    title: str
    since: float


class SessionManager:
    def __init__(
        self,
        config: ManagerConfig,
        adapter_factory: AdapterFactory,
        services: Callable[[], SessionServices],
    ) -> None:
        self._cfg = config
        self._factory = adapter_factory
        self._services = services
        self._sessions: dict[str, Session] = {}
        self._tasks: dict[str, asyncio.Task[str]] = {}
        self._history: deque[dict[str, Any]] = deque(maxlen=HISTORY)
        # Ended sessions stay reachable a while: their notes can still be posted.
        self._ended: dict[str, Session | ArchivedSession] = {}
        if config.archive is not None:
            agent = services().agent
            for data in config.archive.load()[-KEEP_ENDED:]:
                old = ArchivedSession(data, agent)
                if old.id:
                    self._history.append(old.status())
                    self._ended[old.id] = old
        # Living in the home room: off when the operator sends it away from there.
        self.home_enabled = config.home is not None
        self.brain_name = config.brain.use  # which brain option answers (all sessions)
        self._next: _Next | None = None  # a scheduled meeting waiting for this one to end
        self._home_failures = 0
        self._home_next_try = 0.0

    def platforms(self) -> list[str]:
        return [p for p, s in self._cfg.platforms.items() if s.allowed_hosts]

    async def start(
        self,
        platform: str,
        url: str,
        mode: Mode = "meeting",
        eagerness: float | None = None,
        title: str = "",
    ) -> Session:
        settings = self._cfg.platforms.get(platform)
        if settings is None or not settings.allowed_hosts:
            raise ManagerError(f"unknown or disabled platform {platform!r}")
        check_url(url, settings.allowed_hosts)
        if self.in_meeting(url):
            raise ManagerError("already in that meeting")
        # One account per platform (one browser profile, one seat): joining another
        # room there moves the persona, as it would a person.
        for other in [x for x in self._live() if x.status()["platform"] == platform]:
            event(log, "moving to another room", session=other.id, platform=platform)
            await other.leave("moved to another room")
            task = self._tasks.get(other.id)
            if task is not None:
                await asyncio.wait({task}, timeout=30)
        if len(self._live()) >= self._cfg.max_sessions:
            raise ManagerError("too many concurrent sessions")
        sid = secrets.token_hex(4)
        config = SessionConfig(
            target=MeetingTarget(platform, url, self._cfg.display_name),
            mode=mode,
            eagerness=self._cfg.default_eagerness if eagerness is None else eagerness,
            presence=self._cfg.presence,
            brain=self._cfg.brain,
            interruptions=self._cfg.interruptions,
            greet_on_join=settings.greet_on_join,
            title=title[:100],
        )
        session = Session(sid, self._factory(platform), config, self._services())
        session.set_brain(self.brain_name)
        self._sessions[sid] = session
        task = asyncio.create_task(session.run(), name=f"session-{sid}")
        task.add_done_callback(functools.partial(self._finished, sid))
        self._tasks[sid] = task
        event(log, "session started", session=sid, platform=platform, mode=mode)
        return session

    def _finished(self, sid: str, task: asyncio.Task[str]) -> None:
        session = self._sessions.pop(sid, None)
        self._tasks.pop(sid, None)
        home = self._cfg.home
        if (
            session is not None
            and home is not None
            and self._is_home(session)
            and session.end_reason == "asked to leave"  # someone at home asked it to go
        ):
            self._home_next_try = time.monotonic() + home.away_when_asked_s
            event(log, "away from home for a while", seconds=home.away_when_asked_s)
        if session is not None:
            self._history.append(session.status())
            self._ended[sid] = session
            self._archive(session)
            while len(self._ended) > KEEP_ENDED:
                self._ended.pop(next(iter(self._ended)))
        if not task.cancelled() and task.exception() is not None:
            event(log, "session crashed", logging.ERROR, session=sid, error=repr(task.exception()))

    def _archive(self, session: Session | ArchivedSession) -> None:
        if self._cfg.archive is None:
            return
        try:
            if isinstance(session, ArchivedSession):
                self._cfg.archive.save(session.id, *session.saved())
            else:
                self._cfg.archive.save(
                    session.id, session.status(), session.transcript(0), session.people()
                )
        except OSError as exc:
            event(log, "could not keep the meeting on disk", logging.WARNING, error=str(exc))

    async def keep_archive(self) -> None:
        """Forever: write live meetings to disk, so a crash or restart loses little."""
        while True:
            await asyncio.sleep(ARCHIVE_EVERY_S)
            for s in self._live():
                self._archive(s)

    def _live(self) -> list[Session]:
        return list(self._sessions.values())

    def get(self, sid: str) -> Session:
        session = self._sessions.get(sid) or self._ended.get(sid)
        if not isinstance(session, Session):
            raise ManagerError("no such session")
        return session

    def get_record(self, sid: str) -> Session | ArchivedSession:
        """A live or ended meeting, including ones from before a restart (read the
        transcript, post the notes)."""
        session = self._sessions.get(sid) or self._ended.get(sid)
        if session is None:
            raise ManagerError("no such session")
        return session

    def statuses(self) -> list[dict[str, Any]]:
        return [s.status() for s in self._live()]

    def history(self) -> list[dict[str, Any]]:
        # Ended meetings are read fresh: their notes state can change after they end.
        return [
            self._ended[sid].status() if (sid := h.get("id")) in self._ended else h
            for h in self._history
        ]

    async def leave(self, sid: str, reason: str = "requested") -> None:
        session = self.get(sid)
        if reason == "requested" and self.home_enabled and self._is_home(session):
            self.home_enabled = False  # the operator sent it away: don't walk back in
            event(log, "home: stopped returning (sent away by the operator)")
        await session.leave(reason)

    # -- home ---------------------------------------------------------------------------

    def _is_home(self, session: Session) -> bool:
        home = self._cfg.home
        return home is not None and same_meeting_key(session.status()["url"]) == (
            same_meeting_key(home.url)
        )

    # -- the next meeting ---------------------------------------------------------------

    async def start_scheduled(self, platform: str, url: str, mode: Mode, title: str) -> None:
        """A scheduled meeting is due. If it is in another meeting on that platform
        (not just at home), it finishes that one first: see next_step."""
        if self.in_meeting(url):
            return
        busy = [s for s in self._live() if s.status()["platform"] == platform]
        if not busy or all(self._is_home(s) for s in busy):
            await self.start(platform, url, mode, title=title)
            return
        self._next = _Next(platform, url, mode, title, time.monotonic())
        for s in busy:
            s.set_empty_grace(HANDOFF_EMPTY_S)
        event(log, "next meeting waits for this one to wrap up", next=title)

    async def keep_next(self) -> None:
        while True:
            await asyncio.sleep(HANDOFF_CHECK_S)
            try:
                await self.next_step()
            except Exception as exc:  # the loop must outlive any one attempt
                event(log, "next-meeting check failed", logging.WARNING, error=repr(exc)[:200])

    async def next_step(self) -> None:
        nxt = self._next
        if nxt is None:
            return
        busy = [
            s
            for s in self._live()
            if s.status()["platform"] == nxt.platform
            and s.state not in (State.LEAVING, State.ENDED)
        ]
        if busy:
            current = busy[0]
            overdue = time.monotonic() - nxt.since >= HANDOFF_GRACE_S
            if not overdue or current.engaged(HANDOFF_ENGAGED_S):
                return
            event(log, "moving on to the next meeting", next=nxt.title)
            await current.move_on("moving to the next meeting")
            task = self._tasks.get(current.id)
            if task is not None:
                await asyncio.wait({task}, timeout=30)
        self._next = None
        if not self.in_meeting(nxt.url):
            await self.start(nxt.platform, nxt.url, nxt.mode, title=nxt.title)

    def brain_status(self) -> dict[str, Any]:
        return {"use": self.brain_name, "choices": self._cfg.brain.choices()}

    def set_brain(self, name: str) -> dict[str, Any]:
        """Switch every session (and later ones) to brain option `name`."""
        if name not in self._cfg.brain.choices():
            raise ManagerError(f"no brain option named {name!r}")
        self.brain_name = name
        for session in self._live():
            session.set_brain(name)
        event(log, "brain switched", use=name, model=self._cfg.brain.choices()[name])
        return self.brain_status()

    def home_status(self) -> dict[str, Any]:
        home = self._cfg.home
        return {
            "configured": home is not None,
            "enabled": self.home_enabled,
            "name": home.name if home else "",
            "there": any(self._is_home(s) for s in self._live()),
            "failures": self._home_failures,
        }

    def set_home(self, enabled: bool) -> dict[str, Any]:
        if self._cfg.home is None:
            raise ManagerError("no home room configured")
        self.home_enabled = enabled
        self._home_next_try = 0.0
        self._home_failures = 0
        event(log, "home: returning" if enabled else "home: stopped returning")
        return self.home_status()

    async def keep_home(self) -> None:
        """Forever: whenever the persona is in no room on the home platform, go home."""
        while True:
            await asyncio.sleep(HOME_CHECK_S)
            try:
                await self.home_step()
            except Exception as exc:  # the loop must outlive any one attempt
                event(log, "home check failed", logging.WARNING, error=repr(exc)[:200])

    async def home_step(self) -> None:
        home = self._cfg.home
        if home is None or not self.home_enabled or self._next is not None:
            return
        busy = [s for s in self._live() if s.status()["platform"] == home.platform]
        if busy:  # at home, or off in a meeting: it comes back when that ends
            if any(self._is_home(s) and s.state is State.LIVE for s in busy):
                self._home_failures = 0
            return
        now = time.monotonic()
        if now < self._home_next_try:
            return
        event(log, "going home", room=home.name)
        session = await self.start(home.platform, home.url, "resident", title=home.name)
        deadline = now + JOIN_WAIT_S
        joining = (State.CREATED, State.JOINING)
        while session.state in joining and time.monotonic() < deadline:  # noqa: ASYNC110
            await asyncio.sleep(1.0)  # joined, or failed to
        if session.state is not State.LIVE:
            self._home_failures += 1
            backoff = min(HOME_MAX_BACKOFF_S, HOME_CHECK_S * 2**self._home_failures)
            self._home_next_try = now + backoff
            event(log, "could not get home; will retry", logging.WARNING, retry_s=round(backoff))

    def set_eagerness(self, sid: str, eagerness: float) -> float:
        session = self.get(sid)
        session.set_eagerness(eagerness)
        return session.eagerness

    def deliver(self, result: DelegationResult) -> bool:
        if any(s.on_delegation_result(result) for s in self._live()):
            return True
        # An ended meeting: its notes were being posted; keep the outcome on disk.
        for old in self._ended.values():
            if old.on_delegation_result(result):
                self._archive(old)
                return True
        return False

    def in_meeting(self, url: str) -> bool:
        key = same_meeting_key(url)
        return any(
            s.state is not State.ENDED and same_meeting_key(s.status()["url"]) == key
            for s in self._live()
        )

    async def wait_idle(self) -> None:
        """Return once no session is running."""
        while self._tasks:
            await asyncio.wait(list(self._tasks.values()))

    async def shutdown(self) -> None:
        for s in self._live():
            await s.leave("service stopping")
        if self._tasks:
            await asyncio.wait(list(self._tasks.values()), timeout=30)
