from __future__ import annotations

import asyncio
import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from cumulus.agentlink.link import DelegationResult, NullAgentLink
from cumulus.cli import panel_url
from cumulus.config.settings import (
    BrainOption,
    BrainSettings,
    HomeSettings,
    Persona,
    PlatformSettings,
    PresencePolicy,
    RoomEntry,
    ScheduleEntry,
)
from cumulus.control.api import create_app
from cumulus.control.scheduler import ScheduleError, Scheduler, next_fire
from cumulus.core.clock import SystemClock
from cumulus.gate.policy import Gate
from cumulus.protocol.catalog import load_catalog
from cumulus.session.manager import ManagerConfig, ManagerError, SessionManager, check_url
from cumulus.session.session import SessionServices
from cumulus.testing.fakes import FakeAdapter, ScriptedChat, ScriptedTranscriber
from cumulus.voice.tts import ToneSynthesizer

PERSONA = Persona(name="Nova", personality="Shy cloud.")
TOKEN = SecretStr("control-token-123")
AUTH = {"Authorization": f"Bearer {TOKEN.get_secret_value()}"}


def services() -> SessionServices:
    from cumulus.audio.vad import EnergyVad

    return SessionServices(
        clock=SystemClock(),
        persona=PERSONA,
        catalog=load_catalog(),
        transcriber=ScriptedTranscriber([]),
        synthesizer=ToneSynthesizer(16_000),
        chat=ScriptedChat(),
        gate=Gate(PERSONA.all_names(), None),
        vad_factory=EnergyVad,
        agent=NullAgentLink(),
    )


def manager(
    max_sessions: int = 2, home: HomeSettings | None = None, brain: BrainSettings | None = None
) -> tuple[SessionManager, list[FakeAdapter]]:
    adapters: list[FakeAdapter] = []

    def factory(platform: str) -> FakeAdapter:
        adapters.append(FakeAdapter())
        return adapters[-1]

    cfg = ManagerConfig(
        platforms={
            "tandem": PlatformSettings(
                allowed_hosts=("tandem.chat", "*.tandem.chat"), greet_on_join=False
            ),
            "off": PlatformSettings(),
        },
        presence=PresencePolicy(),
        brain=brain or BrainSettings(endpoint="x", model="m"),
        max_sessions=max_sessions,
        display_name="Nova",
        default_eagerness=2,
        home=home,
    )
    return SessionManager(cfg, factory, services), adapters


@pytest.mark.parametrize(
    ("url", "ok"),
    [
        ("https://app.tandem.chat/room/standup", True),
        ("https://tandem.chat/x", True),
        ("http://app.tandem.chat/room", False),  # not https
        ("https://evil.example/tandem.chat", False),
        ("https://tandem.chat.evil.example/", False),
        ("https://user:pw@app.tandem.chat/", False),
        ("javascript:alert(1)", False),
        ("https://app.tandem.chat/" + "a" * 3000, False),
    ],
)
def test_url_allowlist(url: str, ok: bool) -> None:
    allowed = ("tandem.chat", "*.tandem.chat")
    if ok:
        check_url(url, allowed)
    else:
        with pytest.raises(ManagerError):
            check_url(url, allowed)


async def test_manager_lifecycle_and_limits() -> None:
    mgr, adapters = manager(max_sessions=1)
    with pytest.raises(ManagerError, match="disabled"):
        await mgr.start("off", "https://tandem.chat/a")
    with pytest.raises(ManagerError, match="unknown"):
        await mgr.start("zoom", "https://zoom.us/a")
    s = await mgr.start("tandem", "https://app.tandem.chat/room/a", eagerness=5)
    await asyncio.sleep(0.1)
    assert mgr.statuses()[0]["state"] == "live"
    with pytest.raises(ManagerError, match="already"):
        await mgr.start("tandem", "https://app.tandem.chat/room/a")
    # One seat per platform: another room there moves it rather than failing.
    moved = await mgr.start("tandem", "https://app.tandem.chat/room/b")
    await asyncio.sleep(0.1)
    assert adapters[0].left
    assert mgr.history()[-1]["end_reason"] == "moved to another room"
    assert [st["id"] for st in mgr.statuses()] == [moved.id]
    assert mgr.set_eagerness(moved.id, 42) == 10
    await mgr.leave(moved.id)
    await asyncio.sleep(0.3)
    assert mgr.statuses() == []
    assert mgr.history()[-1]["end_reason"] == "requested"
    assert s.id != moved.id


def test_next_fire_respects_days_and_timezone() -> None:
    entry = ScheduleEntry(
        name="scrum",
        days=("mon", "tue", "wed", "thu", "fri"),
        time="09:58",
        tz="Europe/Brussels",
        platform="tandem",
        target="https://tandem.chat/x",
    )
    friday_evening = datetime(2026, 10, 30, 18, 0, tzinfo=UTC)  # Fri
    nxt = next_fire(entry, friday_evening)
    assert nxt.strftime("%a %H:%M") == "Mon 09:58"
    assert nxt.utcoffset() is not None
    bad = entry.model_copy(update={"tz": "Mars/Olympus"})
    with pytest.raises(ScheduleError):
        next_fire(bad, friday_evening)


async def test_scheduler_persists_runtime_entries(tmp_path: Path) -> None:
    fired: list[str] = []

    async def fire(e: ScheduleEntry) -> None:
        fired.append(e.name)

    state = tmp_path / "schedules.json"
    fixed = (ScheduleEntry(name="cfg", days=("mon",), time="09:00", platform="t", target="u"),)
    sched = Scheduler(SystemClock(), fixed, state, fire)
    sched.add(ScheduleEntry(name="extra", days=("tue",), time="10:00", platform="t", target="u"))
    assert state.stat().st_mode & 0o077 == 0
    with pytest.raises(ScheduleError):
        sched.remove("cfg")
    reloaded = Scheduler(SystemClock(), fixed, state, fire)
    assert {e.name for e in reloaded.entries()} == {"cfg", "extra"}
    assert reloaded.remove("extra")
    assert not reloaded.remove("extra")


def client(tmp_path: Path) -> tuple[TestClient, SessionManager]:
    mgr, _ = manager()
    sched = Scheduler(SystemClock(), (), tmp_path / "s.json", lambda e: asyncio.sleep(0))
    app = create_app(
        mgr, sched, NullAgentLink(), TOKEN, SecretStr("cb-token"), ("testserver", "testserver:*")
    )
    return TestClient(app), mgr


def test_rooms_come_from_config(tmp_path: Path) -> None:
    mgr, _ = manager()
    sched = Scheduler(SystemClock(), (), tmp_path / "s.json", lambda e: asyncio.sleep(0))
    rooms = (RoomEntry(name="Daily scrum", platform="tandem", url="https://tandem.chat/r/1"),)
    app = create_app(mgr, sched, NullAgentLink(), TOKEN, None, ("testserver",), rooms)
    with TestClient(app) as tc:
        body = tc.get("/v1/rooms", headers=AUTH).json()
    assert body["rooms"] == [
        {"name": "Daily scrum", "platform": "tandem", "url": "https://tandem.chat/r/1"}
    ]
    assert "tandem" in body["platforms"]


def test_join_names_the_session_after_its_room(tmp_path: Path) -> None:
    mgr, _ = manager()
    sched = Scheduler(SystemClock(), (), tmp_path / "s.json", lambda e: asyncio.sleep(0))
    rooms = (RoomEntry(name="Daily scrum", platform="tandem", url="https://tandem.chat/r/1"),)
    app = create_app(mgr, sched, NullAgentLink(), TOKEN, None, ("testserver",), rooms)
    with TestClient(app) as tc:
        r = tc.post(
            "/v1/sessions",
            headers=AUTH,
            json={"platform": "tandem", "url": "https://TANDEM.chat/r/1/"},
        )
        assert r.json()["title"] == "Daily scrum"
        tc.delete(f"/v1/sessions/{r.json()['id']}", headers=AUTH)


def test_api_requires_token_except_health(tmp_path: Path) -> None:
    tc, _ = client(tmp_path)
    with tc:
        assert tc.get("/healthz").status_code == 200
        assert tc.get("/v1/sessions").status_code == 401
        assert tc.get("/v1/sessions", headers={"Authorization": "Bearer wrong"}).status_code == 401
        assert tc.post("/mcp", json={}).status_code == 401
        assert tc.get("/v1/sessions", headers=AUTH).json()["sessions"] == []
        # the callback route uses its own token, not the control token
        r = tc.post("/v1/delegations/t1/result", json={"ok": True, "summary": "x"}, headers=AUTH)
        assert r.status_code == 401


def test_api_join_patch_leave(tmp_path: Path) -> None:
    tc, _ = client(tmp_path)
    with tc:
        bad = tc.post(
            "/v1/sessions",
            headers=AUTH,
            json={"platform": "tandem", "url": "https://evil.example/"},
        )
        assert bad.status_code == 409
        assert "not allowed" in bad.json()["error"]
        junk = tc.post(
            "/v1/sessions", headers=AUTH, json={"platform": "tandem", "url": "x", "extra": 1}
        )
        assert junk.status_code == 422
        r = tc.post(
            "/v1/sessions",
            headers=AUTH,
            json={"platform": "tandem", "url": "https://app.tandem.chat/r/1", "eagerness": 3},
        )
        assert r.status_code == 201
        sid = r.json()["id"]
        assert (
            tc.patch(f"/v1/sessions/{sid}", headers=AUTH, json={"eagerness": 7}).json()["eagerness"]
            == 7
        )
        recolored = tc.patch(f"/v1/sessions/{sid}", headers=AUTH, json={"palette": "teal"})
        assert recolored.json()["palette"] == "teal"
        assert "teal" in recolored.json()["palettes"]
        bogus = tc.patch(f"/v1/sessions/{sid}", headers=AUTH, json={"palette": "plaid"})
        assert bogus.status_code == 409
        muted = tc.patch(f"/v1/sessions/{sid}", headers=AUTH, json={"muted": True}).json()
        assert muted["muted"] is True
        # Muted: asking it to speak is refused, not silently ignored.
        assert tc.post(f"/v1/sessions/{sid}/speak", headers=AUTH).status_code == 409
        calm = tc.patch(f"/v1/sessions/{sid}", headers=AUTH, json={"interruptible": False})
        assert calm.json()["interruptible"] is False
        assert tc.post(f"/v1/sessions/{sid}/hush", headers=AUTH).status_code == 202
        script = tc.get(f"/v1/sessions/{sid}/transcript?since=0", headers=AUTH).json()
        assert script == {"next": 0, "lines": []}
        assert tc.post("/v1/sessions/nope/hush", headers=AUTH).status_code == 409
        assert tc.delete(f"/v1/sessions/{sid}", headers=AUTH).status_code == 202
        unknown = tc.post(
            "/v1/delegations/nope/result",
            json={"ok": True, "summary": "x"},
            headers={"Authorization": "Bearer cb-token"},
        )
        assert unknown.status_code == 404


def panel_client(tmp_path: Path, dist: Path | None) -> tuple[TestClient, SessionManager]:
    mgr, _ = manager()
    sched = Scheduler(SystemClock(), (), tmp_path / "s.json", lambda e: asyncio.sleep(0))
    app = create_app(
        mgr, sched, NullAgentLink(), TOKEN, None, ("testserver", "testserver:*"), panel_dir=dist
    )
    return TestClient(app), mgr


def built_panel(tmp_path: Path) -> Path:
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<!doctype html><title>panel</title>", encoding="utf-8")
    (dist / "assets" / "app.js").write_text("console.log('panel');", encoding="utf-8")
    (tmp_path / "outside.txt").write_text("not for the web", encoding="utf-8")
    return dist


def test_panel_is_served_without_a_token(tmp_path: Path) -> None:
    tc, _ = panel_client(tmp_path, built_panel(tmp_path))
    with tc:
        page = tc.get("/panel/")
        assert page.status_code == 200
        assert "<title>panel</title>" in page.text
        assert page.headers["x-frame-options"] == "DENY"
        assert tc.get("/panel/assets/app.js").status_code == 200
        assert tc.head("/panel/").status_code == 200
        assert tc.get("/panel").status_code == 200  # redirects to /panel/
        assert tc.get("/panel/missing.js").status_code == 404


def test_panel_exposes_no_api_data_and_no_writes(tmp_path: Path) -> None:
    tc, _ = panel_client(tmp_path, built_panel(tmp_path))
    with tc:
        joined = tc.post(
            "/v1/sessions",
            headers=AUTH,
            json={"platform": "tandem", "url": "https://app.tandem.chat/r/secret-room"},
        ).json()
        for path in ("/panel/", "/panel/assets/app.js"):
            body = tc.get(path).text
            assert joined["id"] not in body
            assert "secret-room" not in body
            assert TOKEN.get_secret_value() not in body
        # The exemption is for reads under /panel only.
        assert tc.post("/panel/", json={}).status_code == 401
        assert tc.delete(f"/panel/{joined['id']}").status_code == 401
        assert tc.get("/panelx").status_code == 401
        # Dot-dot paths neither reach the API nor read files outside the build.
        for path in ("/panel/../v1/sessions", "/panel/%2e%2e/v1/sessions", "/panel/../outside.txt"):
            r = tc.get(path)
            assert "secret-room" not in r.text
            assert "not for the web" not in r.text


def test_api_stays_gated_when_the_panel_is_mounted(tmp_path: Path) -> None:
    tc, _ = panel_client(tmp_path, built_panel(tmp_path))
    with tc:
        assert tc.get("/healthz").status_code == 200
        for path in ("/v1/sessions", "/v1/rooms", "/v1/history", "/v1/schedules"):
            assert tc.get(path).status_code == 401, path
        assert tc.post("/v1/sessions/x/hush").status_code == 401
        assert tc.post("/mcp", json={}).status_code == 401
        assert tc.get("/v1/sessions", headers=AUTH).status_code == 200


def test_missing_panel_build_does_not_crash(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING, logger="cumulus.control.api"):
        tc, _ = panel_client(tmp_path, tmp_path / "no-such-dist")
    assert "control panel not served" in caplog.text
    with tc:
        assert tc.get("/healthz").status_code == 200
        assert tc.get("/v1/sessions", headers=AUTH).status_code == 200
        # Not mounted, so nothing under /panel skips the token either.
        assert tc.get("/panel/").status_code == 401
        assert tc.get("/panel/", headers=AUTH).status_code == 404


def test_panel_url_puts_the_token_in_the_fragment() -> None:
    assert panel_url("127.0.0.1", 8765, "tok") == "http://127.0.0.1:8765/panel/#token=tok"
    assert panel_url("0.0.0.0", 9000, "tok") == "http://127.0.0.1:9000/panel/#token=tok"
    assert panel_url("fd00::1", 9000, "tok") == "http://[fd00::1]:9000/panel/#token=tok"


def _rpc(tc: TestClient, method: str, params: dict[str, Any], rid: int) -> dict[str, Any]:
    r = tc.post(
        "/mcp",
        headers={
            **AUTH,
            "Accept": "application/json, text/event-stream",
            "Content-Type": "application/json",
        },
        content=json.dumps({"jsonrpc": "2.0", "id": rid, "method": method, "params": params}),
    )
    assert r.status_code == 200, r.text
    body: dict[str, Any] = r.json()
    return body


def test_mcp_lists_and_calls_tools(tmp_path: Path) -> None:
    tc, _ = client(tmp_path)
    with tc:
        init = _rpc(
            tc,
            "initialize",
            {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {"name": "test", "version": "0"},
            },
            1,
        )
        assert "result" in init
        tools = _rpc(tc, "tools/list", {}, 2)["result"]["tools"]
        names = {t["name"] for t in tools}
        assert {
            "join_meeting",
            "leave_meeting",
            "list_sessions",
            "set_eagerness",
            "stop_talking",
            "set_muted",
            "add_schedule",
        } <= names
        listed = _rpc(tc, "tools/call", {"name": "list_sessions", "arguments": {}}, 3)
        assert "result" in listed
        refused = _rpc(
            tc,
            "tools/call",
            {
                "name": "join_meeting",
                "arguments": {"platform": "tandem", "url": "https://evil.example/"},
            },
            4,
        )
        assert refused["result"]["isError"] is True


async def test_an_ended_session_keeps_its_transcript_and_notes() -> None:
    mgr, _ = manager()
    s = await mgr.start("tandem", "https://app.tandem.chat/room/a")
    await asyncio.sleep(0.1)
    await mgr.leave(s.id)
    await asyncio.sleep(0.3)
    assert mgr.statuses() == []
    assert mgr.get(s.id) is s, "still reachable after it ended"
    assert mgr.get(s.id).transcript() == {"next": 0, "lines": []}


async def test_history_shows_the_notes_outcome_after_the_meeting_ended() -> None:
    mgr, _ = manager()
    s = await mgr.start("tandem", "https://app.tandem.chat/room/a")
    await asyncio.sleep(0.1)
    await mgr.leave(s.id)
    await asyncio.sleep(0.3)
    assert mgr.history()[-1]["notes"] is None
    assert mgr.history()[-1]["ended_at"] is not None
    # Notes were handed over while the meeting ran; the answer arrives after it ended.
    s._notes = {"state": "posting", "channel": "standup", "at": ""}
    s._notes_ticket = "tk"
    s._tickets["tk"] = "post the notes"
    assert mgr.deliver(DelegationResult("tk", False, "no such channel"))
    assert mgr.history()[-1]["notes"]["state"] == "failed"


HOME = HomeSettings(
    platform="tandem", url="https://tandem.chat/app/web?room=Table 1", name="Table 1"
)


async def test_it_goes_home_and_comes_back_after_a_meeting() -> None:
    mgr, adapters = manager(home=HOME)
    await mgr.home_step()
    assert mgr.home_status()["there"] is True
    assert adapters[0].target is not None
    assert adapters[0].target.url == HOME.url
    meeting = await mgr.start("tandem", "https://tandem.chat/app/web?room=Scrum", "meeting")
    assert mgr.home_status()["there"] is False, "one seat: the meeting took it from home"
    await mgr.home_step()
    assert not mgr.home_status()["there"], "not while it is in the meeting"
    await mgr.leave(meeting.id, "room empty")
    await mgr.wait_idle()
    await mgr.home_step()
    assert mgr.home_status()["there"] is True
    await mgr.shutdown()


async def test_sent_away_by_the_operator_it_stays_away() -> None:
    mgr, _ = manager(home=HOME)
    await mgr.home_step()
    (home,) = mgr.statuses()
    await mgr.leave(home["id"])
    await mgr.wait_idle()
    await mgr.home_step()
    assert mgr.statuses() == []
    assert mgr.home_status()["enabled"] is False
    mgr.set_home(True)
    await mgr.home_step()
    assert mgr.home_status()["there"] is True
    await mgr.shutdown()


async def test_a_failed_trip_home_backs_off() -> None:
    mgr, _ = manager(home=HOME)
    mgr._factory = lambda _p: FakeAdapter(fail_join=True)
    await mgr.home_step()
    assert mgr.home_status()["failures"] == 1
    await mgr.home_step()  # too soon: no second attempt
    assert mgr.home_status()["failures"] == 1


def test_no_home_configured_is_an_error() -> None:
    mgr, _ = manager()
    with pytest.raises(ManagerError):
        mgr.set_home(True)


BRAINS = BrainSettings(
    endpoint="x",
    model="big",
    priority=-10,
    options={
        "tiny": BrainOption(
            model="tiny-2b", extra_body={"chat_template_kwargs": {"reasoning_effort": "low"}}
        )
    },
)


async def test_switching_the_brain_reaches_live_and_later_sessions() -> None:
    mgr, _ = manager(brain=BRAINS)
    first = await mgr.start("tandem", "https://tandem.chat/r/1", "resident")
    assert mgr.brain_status() == {"use": "main", "choices": {"main": "big", "tiny": "tiny-2b"}}
    mgr.set_brain("tiny")
    assert first.status()["brain"] == "tiny"
    second = await mgr.start("tandem", "https://tandem.chat/r/2", "resident")
    assert second.status()["brain"] == "tiny"
    with pytest.raises(ManagerError):
        mgr.set_brain("nope")
    await mgr.shutdown()


def test_brain_api(tmp_path: Path) -> None:
    mgr, _ = manager(brain=BRAINS)
    sched = Scheduler(SystemClock(), (), tmp_path / "s.json", lambda e: asyncio.sleep(0))
    app = create_app(mgr, sched, NullAgentLink(), TOKEN, None, ("testserver",))
    with TestClient(app) as tc:
        assert tc.get("/v1/brain", headers=AUTH).json()["use"] == "main"
        assert tc.patch("/v1/brain", headers=AUTH, json={"use": "tiny"}).json()["use"] == "tiny"
        assert tc.patch("/v1/brain", headers=AUTH, json={"use": "x"}).status_code >= 400
        assert tc.patch("/v1/brain", json={"use": "main"}).status_code == 401


SCRUM = "https://tandem.chat/app/web?room=Scrum"
NEXT = "https://tandem.chat/app/web?room=Planning"


async def _live_in(mgr: SessionManager, url: str) -> bool:
    for _ in range(100):
        if any(s["url"] == url and s["state"] == "live" for s in mgr.statuses()):
            return True
        await asyncio.sleep(0.02)
    return False


async def test_a_running_meeting_finishes_before_the_next_one() -> None:
    import cumulus.session.manager as m

    mgr, _ = manager()
    scrum = await mgr.start("tandem", SCRUM, "meeting", title="Scrum")
    assert await _live_in(mgr, SCRUM)
    await mgr.start_scheduled("tandem", NEXT, "meeting", "Planning")
    await mgr.next_step()
    assert await _live_in(mgr, SCRUM), "not overdue yet: it stays"

    assert mgr._next is not None
    mgr._next = m._Next("tandem", NEXT, "meeting", "Planning", mgr._next.since - m.HANDOFF_GRACE_S)
    scrum._last_addressed = scrum._clock.monotonic()  # someone is talking to it
    await mgr.next_step()
    assert await _live_in(mgr, SCRUM), "talked to: it stays past the grace"

    scrum._last_addressed = float("-inf")
    await mgr.next_step()
    assert await _live_in(mgr, NEXT)
    assert scrum.state.value == "ended"
    assert mgr._next is None
    await mgr.shutdown()


async def test_the_next_meeting_starts_once_the_room_has_emptied() -> None:
    mgr, _ = manager()
    scrum = await mgr.start("tandem", SCRUM, "meeting", title="Scrum")
    assert await _live_in(mgr, SCRUM)
    await mgr.start_scheduled("tandem", NEXT, "meeting", "Planning")
    await scrum.leave("room empty")  # what the shortened empty-room wait leads to
    for _ in range(100):
        if scrum.state.value == "ended":
            break
        await asyncio.sleep(0.02)
    await mgr.next_step()
    assert await _live_in(mgr, NEXT)
    await mgr.shutdown()


async def test_home_gives_way_to_a_scheduled_meeting_at_once() -> None:
    mgr, _ = manager(home=HOME)
    await mgr.home_step()
    await mgr.start_scheduled("tandem", NEXT, "meeting", "Planning")
    assert await _live_in(mgr, NEXT)
    assert mgr._next is None
    await mgr.shutdown()
