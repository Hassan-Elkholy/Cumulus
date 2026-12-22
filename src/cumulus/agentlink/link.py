"""The link to the main agent: briefing, delegated work, meeting notes (ADR-0001).

Requests from meetings are always labeled unverified (SECURITY_MODEL): a display
name in a meeting is not an identity. The main agent applies its own policy.
"""

from __future__ import annotations

import logging
import secrets
import time
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol

import httpx
from pydantic import SecretStr

from cumulus.core.log import event
from cumulus.core.queue import EventQueue

log = logging.getLogger(__name__)

MAX_TASK_CHARS = 2000
MAX_SUMMARY_CHARS = 1500
MAX_IDENTITY_CHARS = 12_000
MAX_MEMORY_CHARS = 8_000
BRIEFING_TTL_S = 600.0  # identity and team memory change rarely; refetch at most this often


class DelegationError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class DelegationRequest:
    task: str
    requested_by: str  # display label from the meeting; NOT verified
    meeting: str  # human-readable meeting reference
    platform: str
    session_id: str
    # Seconds the main agent has (someone is waiting); None: take your time.
    time_budget_s: float | None = 90.0


@dataclass(frozen=True, slots=True)
class DelegationResult:
    ticket: str
    ok: bool
    summary: str  # short, speakable outcome


@dataclass(frozen=True, slots=True)
class Briefing:
    """Who the persona is and what it knows, from the main agent (one source of truth)."""

    name: str
    identity: str  # the main agent's own character prompt
    memory: str  # shared team knowledge, already framed as data
    notes_channels: tuple[str, ...] = ()  # where meeting notes may be posted


NotesKind = Literal["summary", "transcript", "both"]


class AgentLink(Protocol):
    @property
    def can_delegate(self) -> bool: ...

    async def delegate(self, request: DelegationRequest) -> str:
        """Hand off a task; returns a ticket id at once. Raises DelegationError."""
        ...

    def results(self) -> AsyncIterator[DelegationResult]: ...

    async def briefing(self) -> Briefing | None:
        """The persona's identity and team memory, or None if unavailable."""
        ...

    async def post_notes(
        self,
        channel: str,
        kind: NotesKind,
        meeting: str,
        lines: Sequence[dict[str, Any]],
        participants: Sequence[str] = (),
    ) -> str:
        """Have the main agent clean up, summarize and post the transcript; returns a
        ticket whose result arrives like a delegation's. `participants`: everyone seen
        in the meeting, spelled as the platform shows them (for names the speech
        recognition got wrong). Raises DelegationError."""
        ...

    def deliver(self, result: DelegationResult) -> bool:
        """Called by the control plane when the main agent reports back."""
        ...


class NullAgentLink:
    """No main agent configured: delegation is unavailable and says so."""

    def __init__(self) -> None:
        self._results: EventQueue[DelegationResult] = EventQueue(64, droppable=lambda _: False)

    @property
    def can_delegate(self) -> bool:
        return False

    async def delegate(self, request: DelegationRequest) -> str:
        raise DelegationError("no main agent is connected")

    def results(self) -> AsyncIterator[DelegationResult]:
        return aiter(self._results)

    async def briefing(self) -> Briefing | None:
        return None

    async def post_notes(
        self,
        channel: str,
        kind: NotesKind,
        meeting: str,
        lines: Sequence[dict[str, Any]],
        participants: Sequence[str] = (),
    ) -> str:
        raise DelegationError("no main agent is connected")

    def deliver(self, result: DelegationResult) -> bool:
        return False


class HttpAgentLink:
    """Client for the main-agent endpoints specified in docs/integration/main-agent.md."""

    def __init__(
        self, http: httpx.AsyncClient, base_url: str, token: SecretStr, callback_url: str
    ) -> None:
        self._http = http
        self._url = base_url.rstrip("/") + "/api/meeting/delegate"
        self._briefing_url = base_url.rstrip("/") + "/api/meeting/briefing"
        self._notes_url = base_url.rstrip("/") + "/api/meeting/notes"
        self._briefing: Briefing | None = None
        self._briefing_at = float("-inf")
        self._headers = {"Authorization": f"Bearer {token.get_secret_value()}"}
        self._callback = callback_url
        self._pending: set[str] = set()
        self._results: EventQueue[DelegationResult] = EventQueue(256, droppable=lambda _: False)

    @property
    def can_delegate(self) -> bool:
        return True

    async def delegate(self, request: DelegationRequest) -> str:
        ticket = secrets.token_urlsafe(12)
        body = {
            "ticket": ticket,
            "task": request.task[:MAX_TASK_CHARS],
            "requested_by": {"display_name": request.requested_by[:120], "verified": False},
            "context": {
                "source": "meeting",
                "platform": request.platform,
                "meeting": request.meeting[:200],
                "scope": "public",
                "session": request.session_id,  # one chat thread per meeting
            },
            "callback_url": f"{self._callback.rstrip('/')}/{ticket}/result",
            "time_budget_s": request.time_budget_s,
        }
        try:
            resp = await self._http.post(self._url, json=body, headers=self._headers, timeout=10)
        except httpx.HTTPError as exc:
            raise DelegationError(f"delegation failed: {type(exc).__name__}") from exc
        if resp.status_code not in (httpx.codes.OK, httpx.codes.ACCEPTED):
            raise DelegationError(f"delegation refused: HTTP {resp.status_code}")
        self._pending.add(ticket)
        event(log, "task delegated", ticket=ticket, session=request.session_id)
        return ticket

    def results(self) -> AsyncIterator[DelegationResult]:
        return aiter(self._results)

    async def post_notes(
        self,
        channel: str,
        kind: NotesKind,
        meeting: str,
        lines: Sequence[dict[str, Any]],
        participants: Sequence[str] = (),
    ) -> str:
        ticket = secrets.token_urlsafe(12)
        body = {
            "ticket": ticket,
            "channel": channel,
            "kind": kind,
            "meeting": meeting[:100],
            "transcript": list(lines),
            "participants": [p[:60] for p in participants][:50],
            "callback_url": f"{self._callback.rstrip('/')}/{ticket}/result",
        }
        try:
            resp = await self._http.post(
                self._notes_url, json=body, headers=self._headers, timeout=20
            )
        except httpx.HTTPError as exc:
            raise DelegationError(f"posting notes failed: {type(exc).__name__}") from exc
        if resp.status_code not in (httpx.codes.OK, httpx.codes.ACCEPTED):
            raise DelegationError(f"posting notes refused: HTTP {resp.status_code}")
        self._pending.add(ticket)
        event(
            log, "meeting notes requested", ticket=ticket, kind=kind, lines=len(body["transcript"])
        )
        return ticket

    async def briefing(self) -> Briefing | None:
        """Fetched at most every BRIEFING_TTL_S; on failure the last good one is kept."""
        if time.monotonic() - self._briefing_at < BRIEFING_TTL_S:
            return self._briefing
        try:
            resp = await self._http.get(self._briefing_url, headers=self._headers, timeout=5)
            body = resp.json() if resp.status_code == httpx.codes.OK else None
        except (httpx.HTTPError, ValueError) as exc:
            event(log, "briefing fetch failed", logging.WARNING, error=type(exc).__name__)
            return self._briefing
        fields = body if isinstance(body, dict) else {}
        name, identity, memory = (fields.get(k) for k in ("name", "identity", "memory"))
        if not (isinstance(identity, str) and identity.strip()):
            event(log, "briefing unavailable", logging.WARNING, status=resp.status_code)
            return self._briefing
        channels = fields.get("notes_channels")
        self._briefing = Briefing(
            name=name[:60] if isinstance(name, str) else "",
            identity=identity[:MAX_IDENTITY_CHARS],
            memory=memory[:MAX_MEMORY_CHARS] if isinstance(memory, str) else "",
            notes_channels=tuple(
                c[:80]
                for c in (channels if isinstance(channels, list) else [])[:20]
                if isinstance(c, str) and c
            ),
        )
        self._briefing_at = time.monotonic()
        event(log, "briefing loaded", identity_chars=len(identity), memory_chars=len(memory or ""))
        return self._briefing

    def deliver(self, result: DelegationResult) -> bool:
        """Accept a result only for a ticket we issued, once."""
        if result.ticket not in self._pending:
            return False
        self._pending.discard(result.ticket)
        self._results.put(
            DelegationResult(result.ticket, result.ok, result.summary[:MAX_SUMMARY_CHARS])
        )
        return True
