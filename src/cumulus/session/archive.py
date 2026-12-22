"""Ended meetings survive a restart: status and transcript on disk, owner-only.

The control panel's History (read the transcript, post the notes) used to live in
memory only, so every restart lost it. Each session is written while it runs and
when it ends; on start, the last day's are loaded back. Files are deleted after
`keep_hours`. They hold what was said in the meeting: the state directory is the
service owner's (mode 0700), and each file is 0600.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from cumulus.agentlink.link import DelegationError, DelegationResult
from cumulus.core.log import event

if TYPE_CHECKING:
    from cumulus.agentlink.link import AgentLink, NotesKind

log = logging.getLogger(__name__)

NOTES_KINDS = ("summary", "transcript", "both")
_SAFE_ID = re.compile(r"^[A-Za-z0-9_-]{1,40}$")


class ArchiveStore:
    def __init__(self, directory: Path, keep_hours: float = 24.0) -> None:
        self._dir = directory
        self._keep_s = keep_hours * 3600

    def save(
        self, sid: str, status: dict[str, Any], record: dict[str, Any], people: list[str]
    ) -> None:
        if not _SAFE_ID.match(sid):
            return
        self._dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        data = {"status": status, "lines": record.get("lines", []), "participants": people}
        tmp = self._dir / f".{sid}.tmp"
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as fh:
            json.dump(data, fh)
        tmp.replace(self._dir / f"{sid}.json")

    def load(self) -> list[dict[str, Any]]:
        """The kept sessions, oldest first; older files are deleted."""
        if not self._dir.is_dir():
            return []
        now = time.time()
        found: list[tuple[float, dict[str, Any]]] = []
        for path in self._dir.glob("*.json"):
            mtime = path.stat().st_mtime
            if now - mtime > self._keep_s:
                with contextlib.suppress(OSError):
                    path.unlink()
                continue
            try:
                data = json.loads(path.read_text())
            except (OSError, ValueError):
                continue
            if isinstance(data, dict) and isinstance(data.get("status"), dict):
                found.append((mtime, data))
        return [d for _, d in sorted(found, key=lambda x: x[0])]


class ArchivedSession:
    """An ended meeting loaded from disk: readable, and its notes can be posted."""

    def __init__(self, data: dict[str, Any], agent: AgentLink) -> None:
        self._status = {**data["status"], "state": "ended", "speaking": False}
        self._lines: list[dict[str, Any]] = [
            ln for ln in data.get("lines", []) if isinstance(ln, dict)
        ]
        self._people = [str(p) for p in data.get("participants", [])][:50]
        self._agent = agent
        self._notes_ticket = ""
        notes = self._status.get("notes")
        if isinstance(notes, dict) and notes.get("state") == "posting":
            # A restart lost the answer: it will never arrive.
            self._status["notes"] = {**notes, "state": "failed"}
        self.id = str(self._status.get("id", ""))

    def status(self) -> dict[str, Any]:
        return dict(self._status)

    def transcript(self, since: int = 0) -> dict[str, Any]:
        return {"next": len(self._lines), "lines": self._lines[since:]}

    def on_delegation_result(self, result: DelegationResult) -> bool:
        if not self._notes_ticket or result.ticket != self._notes_ticket:
            return False
        notes = self._status.get("notes") or {}
        self._status["notes"] = {
            **notes,
            "state": "posted" if result.ok else "failed",
            "at": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        self._notes_ticket = ""
        return True

    def saved(self) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
        """What `ArchiveStore.save` needs to write this meeting back."""
        return self.status(), {"lines": self._lines}, self._people

    def _notes_now(self, state: str, channel: str) -> dict[str, str]:
        return {
            "state": state,
            "channel": channel,
            "at": datetime.now(UTC).isoformat(timespec="seconds"),
        }

    async def post_notes(self, channel: str, kind: str) -> str:
        if kind not in NOTES_KINDS:
            raise DelegationError(f"unknown notes kind {kind!r}")
        payload = [
            {"at": ln.get("at", ""), "speaker": ln.get("speaker", ""), "text": ln.get("text", ""),
             "self": bool(ln.get("self"))}
            for ln in self._lines
        ]  # fmt: skip
        if not payload:
            raise DelegationError("nothing was said in that meeting")
        title = str(self._status.get("title") or self._status.get("url") or "meeting")
        try:
            ticket = await self._agent.post_notes(
                channel, cast("NotesKind", kind), title, payload, participants=self._people
            )
        except DelegationError:
            self._status["notes"] = self._notes_now("failed", channel)
            raise
        self._status["notes"] = self._notes_now("posting", channel)
        self._notes_ticket = ticket
        event(log, "notes posted from an archived meeting", session=self.id)
        return ticket
