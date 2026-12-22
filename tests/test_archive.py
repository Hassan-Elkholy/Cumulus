from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

from cumulus.agentlink.link import DelegationError, DelegationResult
from cumulus.session.archive import ArchivedSession, ArchiveStore


class Agent:
    def __init__(self) -> None:
        self.posted: list[tuple[str, str, str, list[dict[str, object]], list[str]]] = []

    async def post_notes(self, channel, kind, meeting, transcript, participants=()):  # type: ignore[no-untyped-def]
        self.posted.append((channel, kind, meeting, transcript, list(participants)))
        return "ticket-1"


async def test_an_ended_meeting_survives_a_restart(tmp_path: Path) -> None:
    store = ArchiveStore(tmp_path / "meetings")
    lines = [
        {"n": 0, "at": "2026-11-02T10:00:00", "speaker": "Ana", "text": "Hi Nova", "self": False}
    ]
    store.save(
        "abc123", {"id": "abc123", "title": "Daily", "state": "live"}, {"lines": lines}, ["Ana"]
    )
    path = tmp_path / "meetings" / "abc123.json"
    assert oct(path.stat().st_mode & 0o777) == "0o600"

    (data,) = ArchiveStore(tmp_path / "meetings").load()
    agent = Agent()
    old = ArchivedSession(data, agent)  # type: ignore[arg-type]
    assert old.status()["state"] == "ended"
    assert old.transcript(0)["lines"][0]["text"] == "Hi Nova"
    assert await old.post_notes("standup", "summary") == "ticket-1"
    assert agent.posted[0][2] == "Daily"
    assert agent.posted[0][4] == ["Ana"]
    with pytest.raises(DelegationError):
        await old.post_notes("standup", "poem")


def test_old_meetings_are_deleted_and_bad_ids_never_written(tmp_path: Path) -> None:
    store = ArchiveStore(tmp_path, keep_hours=1)
    store.save("old", {"id": "old"}, {"lines": []}, [])
    store.save("../evil", {"id": "x"}, {"lines": []}, [])
    stale = time.time() - 7200
    os.utime(tmp_path / "old.json", (stale, stale))
    assert store.load() == []
    assert not (tmp_path / "old.json").exists()
    assert not any(tmp_path.parent.glob("evil*"))


async def test_notes_state_is_kept_with_an_ended_meeting(tmp_path: Path) -> None:
    store = ArchiveStore(tmp_path)
    lines = [{"at": "2026-11-02T10:00:00", "speaker": "Ana", "text": "Hi", "self": False}]
    store.save("abc", {"id": "abc", "title": "Daily"}, {"lines": lines}, ["Ana"])
    old = ArchivedSession(store.load()[0], Agent())  # type: ignore[arg-type]
    assert old.status().get("notes") is None
    await old.post_notes("standup", "summary")
    assert old.status()["notes"]["state"] == "posting"
    assert not old.on_delegation_result(DelegationResult("other", True, ""))
    assert old.on_delegation_result(DelegationResult("ticket-1", True, "ok"))
    assert old.status()["notes"]["state"] == "posted"
    store.save(old.id, *old.saved())
    again = ArchivedSession(store.load()[0], Agent())  # type: ignore[arg-type]
    assert again.status()["notes"]["state"] == "posted"
    assert again.status()["notes"]["channel"] == "standup"


async def test_a_posting_lost_to_a_restart_shows_failed(tmp_path: Path) -> None:
    notes = {"state": "posting", "channel": "standup", "at": "2026-11-02T10:00:00+00:00"}
    old = ArchivedSession({"status": {"id": "x", "notes": notes}}, Agent())  # type: ignore[arg-type]
    assert old.status()["notes"]["state"] == "failed"


async def test_a_failed_post_from_an_ended_meeting_is_marked_failed() -> None:
    class Down(Agent):
        async def post_notes(self, *a, **k):  # type: ignore[no-untyped-def]
            raise DelegationError("unreachable")

    lines = [{"at": "t", "speaker": "Ana", "text": "Hi", "self": False}]
    old = ArchivedSession({"status": {"id": "x"}, "lines": lines}, Down())  # type: ignore[arg-type]
    with pytest.raises(DelegationError):
        await old.post_notes("standup", "summary")
    assert old.status()["notes"]["state"] == "failed"
