"""The control plane: HTTP API + MCP server, one bearer-token gate (ARCHITECTURE §5).

Auth fails closed: the app refuses to start without a control token, every
route except /healthz needs it, and delegation callbacks need their own token.
"""

from __future__ import annotations

import hmac
import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from mcp.server.mcpserver import MCPServer
from mcp.server.transport_security import TransportSecuritySettings
from pydantic import BaseModel, ConfigDict, Field, SecretStr

from cumulus.adapters.browser.navigator import with_goal
from cumulus.agentlink.link import AgentLink, DelegationError, DelegationResult
from cumulus.config.settings import RoomEntry, ScheduleEntry
from cumulus.control.scheduler import ScheduleError, Scheduler
from cumulus.hearing.voices import VoiceBook
from cumulus.session.manager import ManagerError, SessionManager, same_meeting_key

log = logging.getLogger(__name__)

CALLBACK_PREFIX = "/v1/delegations/"
PANEL_PREFIX = "/panel"


class _In(BaseModel):
    model_config = ConfigDict(extra="forbid")


class JoinRequest(_In):
    platform: Annotated[str, Field(max_length=40)]
    url: Annotated[str, Field(max_length=2000)] = ""
    # The meeting in words ("Ana's table", "the Marketing room"): found on the page.
    goal: Annotated[str, Field(max_length=120)] = ""
    mode: Literal["meeting", "resident"] = "meeting"
    eagerness: Annotated[float, Field(ge=0, le=10)] | None = None


class HomePatch(_In):
    enabled: bool


class BrainPatch(_In):
    use: Annotated[str, Field(min_length=1, max_length=40)]


class SessionPatch(_In):
    eagerness: Annotated[float, Field(ge=0, le=10)] | None = None
    muted: bool | None = None
    interruptible: bool | None = None
    pause_after_s: Annotated[float, Field(ge=0.2, le=5.0)] | None = None
    palette: Annotated[str, Field(max_length=40)] | None = None


class NotesRequest(_In):
    channel: Annotated[str, Field(min_length=1, max_length=80)]
    kind: Literal["summary", "transcript", "both"] = "summary"


class DelegationCallback(_In):
    ok: bool
    summary: Annotated[str, Field(max_length=1500)]


def _matches(presented: str | None, expected: SecretStr | None) -> bool:
    if not presented or expected is None:
        return False
    return hmac.compare_digest(presented.encode(), expected.get_secret_value().encode())


def _bearer(request: Request) -> str | None:
    header = request.headers.get("authorization", "")
    scheme, _, token = header.partition(" ")
    return token.strip() if scheme.lower() == "bearer" and token else None


def _is_panel_asset(method: str, path: str) -> bool:
    """Only reads under /panel are open: nothing else (and no write) skips the token."""
    return method in ("GET", "HEAD") and (
        path == PANEL_PREFIX or path.startswith(PANEL_PREFIX + "/")
    )


def room_title(rooms: tuple[RoomEntry, ...], url: str) -> str:
    """The configured name of the room at `url`, or "" for an unlisted one."""
    key = same_meeting_key(url)
    return next((r.name for r in rooms if same_meeting_key(r.url) == key), "")


def _target(rooms: tuple[RoomEntry, ...], platform: str, url: str, goal: str) -> tuple[str, str]:
    """Where to go and what to call it. A goal without a link starts from the app
    page of the platform's configured rooms."""
    goal = goal.strip()
    if not goal:
        if not url:
            raise ManagerError("a link or a goal is needed")
        return url, room_title(rooms, url)
    if not url:
        base = next((r.url for r in rooms if r.platform == platform), "")
        if not base:
            raise ManagerError(f"no start page known for {platform!r}; give a link too")
        url = base
    return with_goal(url, goal), goal


def create_app(
    manager: SessionManager,
    scheduler: Scheduler,
    agent: AgentLink,
    control_token: SecretStr,
    callback_token: SecretStr | None,
    allowed_hosts: tuple[str, ...],
    rooms: tuple[RoomEntry, ...] = (),
    panel_dir: Path | None = None,
    voices: VoiceBook | None = None,
) -> FastAPI:
    if not control_token.get_secret_value():
        raise ValueError("control token must not be empty")  # fail closed
    mcp = build_mcp(manager, scheduler, rooms)
    mcp_app = mcp.streamable_http_app(
        streamable_http_path="/mcp",
        stateless_http=True,
        json_response=True,
        transport_security=TransportSecuritySettings(
            enable_dns_rebinding_protection=True,
            allowed_hosts=list(allowed_hosts),
            allowed_origins=[],
        ),
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        async with mcp.session_manager.run():
            yield

    # The panel is static files with no data in them; it asks for the token itself and then
    # talks to the token-gated API. A missing build is not fatal: the API works without it.
    panel_enabled = panel_dir is not None and (panel_dir / "index.html").is_file()
    if panel_dir is not None and not panel_enabled:
        log.warning("control panel not served: no build at %s (run `make web-build`)", panel_dir)

    app = FastAPI(
        title="meeting persona control plane",
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )

    @app.middleware("http")
    async def auth(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        path = request.url.path
        if path == "/healthz":
            return await call_next(request)
        if panel_enabled and _is_panel_asset(request.method, path):
            response = await call_next(request)
            # The panel holds a Stop button: never let another site frame it.
            response.headers["X-Frame-Options"] = "DENY"
            response.headers["Referrer-Policy"] = "no-referrer"
            return response
        token = _bearer(request)
        expected = callback_token if path.startswith(CALLBACK_PREFIX) else control_token
        if not _matches(token, expected):
            return JSONResponse({"error": "unauthorized"}, status_code=401)
        return await call_next(request)

    @app.exception_handler(ManagerError)
    async def manager_error(_: Request, exc: ManagerError) -> JSONResponse:
        return JSONResponse({"error": str(exc)}, status_code=409)

    @app.exception_handler(ScheduleError)
    async def schedule_error(_: Request, exc: ScheduleError) -> JSONResponse:
        return JSONResponse({"error": str(exc)}, status_code=400)

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/v1/sessions")
    async def list_sessions() -> dict[str, Any]:
        return {"sessions": manager.statuses(), "recent": manager.history()}

    @app.post("/v1/sessions", status_code=201)
    async def join(req: JoinRequest) -> dict[str, Any]:
        url, title = _target(rooms, req.platform, req.url, req.goal)
        session = await manager.start(req.platform, url, req.mode, req.eagerness, title)
        return session.status()

    @app.get("/v1/sessions/{sid}")
    async def get_session(sid: str) -> dict[str, Any]:
        return manager.get(sid).status()

    @app.patch("/v1/sessions/{sid}")
    async def patch_session(sid: str, req: SessionPatch) -> dict[str, Any]:
        session = manager.get(sid)
        if req.eagerness is not None:
            session.set_eagerness(req.eagerness)
        if req.muted is not None:
            await session.set_muted(req.muted)
        if req.interruptible is not None:
            session.interruptible = req.interruptible
        if req.pause_after_s is not None:
            session.pause_after_s = req.pause_after_s
        if req.palette is not None and not await session.set_palette(req.palette):
            raise ManagerError(f"can't switch to palette {req.palette!r}")
        return session.status()

    @app.post("/v1/sessions/{sid}/unmute-in-call")
    async def unmute_in_call(sid: str) -> dict[str, bool]:
        """Someone in the call muted it: switch the meeting app's mic back on."""
        return {"ok": await manager.get(sid).unmute_in_call()}

    @app.post("/v1/sessions/{sid}/hush", status_code=202)
    async def hush(sid: str) -> dict[str, str]:
        await manager.get(sid).hush()
        return {"status": "hushed"}

    @app.post("/v1/sessions/{sid}/speak", status_code=202)
    async def speak(sid: str) -> dict[str, str]:
        if not manager.get(sid).speak_now():
            raise ManagerError("muted or not in the meeting")
        return {"status": "speaking"}

    @app.post("/v1/sessions/{sid}/notes", status_code=202)
    async def post_notes(sid: str, req: NotesRequest) -> dict[str, str]:
        try:
            ticket = await manager.get_record(sid).post_notes(req.channel, req.kind)
        except DelegationError as exc:
            raise ManagerError(str(exc)) from exc
        return {"status": "posting", "ticket": ticket}

    @app.get("/v1/sessions/{sid}/probe")
    async def probe(sid: str) -> dict[str, Any]:
        return await manager.get(sid).probe()

    @app.get("/v1/sessions/{sid}/tiles")
    async def tiles(sid: str) -> dict[str, Any]:
        return {"tiles": await manager.get(sid).tiles()}

    @app.get("/v1/sessions/{sid}/transcript")
    async def transcript(sid: str, since: int = 0) -> dict[str, Any]:
        return manager.get_record(sid).transcript(max(0, since))

    @app.get("/v1/home")
    async def get_home() -> dict[str, Any]:
        return manager.home_status()

    @app.patch("/v1/home")
    async def patch_home(req: HomePatch) -> dict[str, Any]:
        return manager.set_home(req.enabled)

    @app.get("/v1/brain")
    async def get_brain() -> dict[str, Any]:
        return manager.brain_status()

    @app.patch("/v1/brain")
    async def patch_brain(req: BrainPatch) -> dict[str, Any]:
        return manager.set_brain(req.use)

    @app.get("/v1/history")
    async def history() -> dict[str, Any]:
        return {"sessions": manager.history()}

    @app.get("/v1/rooms")
    async def list_rooms() -> dict[str, Any]:
        return {
            "rooms": [r.model_dump() for r in rooms],
            "platforms": manager.platforms(),
        }

    @app.delete("/v1/sessions/{sid}", status_code=202)
    async def leave(sid: str) -> dict[str, str]:
        await manager.leave(sid)
        return {"status": "leaving"}

    @app.get("/v1/schedules")
    async def schedules() -> dict[str, Any]:
        return {"schedules": [e.model_dump() for e in scheduler.entries()]}

    @app.post("/v1/schedules", status_code=201)
    async def add_schedule(entry: ScheduleEntry) -> dict[str, Any]:
        scheduler.add(entry)
        return entry.model_dump()

    @app.delete("/v1/schedules/{name}")
    async def remove_schedule(name: str) -> dict[str, bool]:
        return {"removed": scheduler.remove(name)}

    @app.get("/v1/voices")
    async def list_voices() -> dict[str, Any]:
        """Voiceprints kept (names and how much speech each was learned from)."""
        return {"enabled": voices is not None, "voices": voices.voices() if voices else []}

    @app.delete("/v1/voices/{name}")
    async def forget_voice(name: str) -> dict[str, bool]:
        """Forget one person's voiceprint for good."""
        return {"removed": voices.forget(name) if voices else False}

    @app.post(CALLBACK_PREFIX + "{ticket}/result", status_code=202)
    async def delegation_result(ticket: str, body: DelegationCallback) -> dict[str, bool]:
        result = DelegationResult(ticket[:64], body.ok, body.summary)
        if not agent.deliver(result):
            raise HTTPException(status_code=404, detail="unknown ticket")
        manager.deliver(result)
        return {"accepted": True}

    if panel_enabled and panel_dir is not None:
        app.mount(PANEL_PREFIX, StaticFiles(directory=panel_dir, html=True), name="panel")

        @app.get(PANEL_PREFIX, include_in_schema=False)
        async def panel_slash() -> RedirectResponse:
            # Relative, so it also works behind a reverse proxy that adds a path prefix.
            return RedirectResponse("panel/", status_code=307)

    app.mount("/", mcp_app)  # serves /mcp; registered last so the API routes win
    return app


def build_mcp(
    manager: SessionManager, scheduler: Scheduler, rooms: tuple[RoomEntry, ...] = ()
) -> MCPServer:
    mcp: MCPServer = MCPServer(
        name="meeting-persona",
        instructions=(
            "Control the meeting persona: join or leave video meetings, check what it is "
            "doing, tune how eager it is to speak, and manage recurring joins."
        ),
    )

    @mcp.tool()
    async def join_meeting(
        platform: str,
        url: str = "",
        mode: Literal["meeting", "resident"] = "meeting",
        eagerness: float | None = None,
        goal: str = "",
    ) -> dict[str, Any]:
        """Join a meeting now: by link, or described in words with `goal` ("Ana's
        table", "the Marketing room"; it finds the way on the page and checks it got
        the right one). mode 'meeting' leaves on its own when the room empties;
        'resident' stays until told to leave. eagerness: 0 (only when named) to 10."""
        if eagerness is not None and not 0 <= eagerness <= 10:
            raise ManagerError("eagerness must be between 0 and 10")
        url, title = _target(rooms, platform, url, goal[:120])
        return (await manager.start(platform, url, mode, eagerness, title)).status()

    @mcp.tool()
    async def leave_meeting(session_id: str) -> str:
        """Leave the meeting of the given session."""
        await manager.leave(session_id)
        return "leaving"

    @mcp.tool()
    async def list_sessions() -> list[dict[str, Any]]:
        """Meetings the persona is in right now."""
        return manager.statuses()

    @mcp.tool()
    async def set_eagerness(session_id: str, eagerness: float) -> float:
        """How readily the persona speaks unprompted: 0 = only when named, 10 = chatty."""
        if not 0 <= eagerness <= 10:
            raise ManagerError("eagerness must be between 0 and 10")
        return manager.set_eagerness(session_id, eagerness)

    @mcp.tool()
    async def stop_talking(session_id: str) -> str:
        """Make the persona stop talking right now (drops the current and queued reply)."""
        await manager.get(session_id).hush()
        return "hushed"

    @mcp.tool()
    async def set_home(enabled: bool) -> dict[str, Any]:
        """Whether the persona lives in its home room (goes back there after meetings)."""
        return manager.set_home(enabled)

    @mcp.tool()
    async def set_brain(use: str) -> dict[str, Any]:
        """Which brain model answers in meetings ("main" or a configured option)."""
        return manager.set_brain(use)

    @mcp.tool()
    async def speak_now(session_id: str) -> bool:
        """Make the persona speak now: it says what the conversation is waiting for."""
        return manager.get(session_id).speak_now()

    @mcp.tool()
    async def set_muted(session_id: str, muted: bool) -> bool:
        """Muted: the persona keeps listening but never speaks until unmuted."""
        session = manager.get(session_id)
        await session.set_muted(muted)
        return session.muted

    @mcp.tool()
    async def unmute_in_call(session_id: str) -> bool:
        """Someone in the call muted the persona: switch the meeting app's mic back on."""
        return await manager.get(session_id).unmute_in_call()

    @mcp.tool()
    async def list_schedules() -> list[dict[str, Any]]:
        """Recurring joins."""
        return [e.model_dump() for e in scheduler.entries()]

    @mcp.tool()
    async def add_schedule(
        name: str,
        days: list[str],
        time: str,
        tz: str,
        platform: str,
        url: str,
        mode: Literal["meeting", "resident"] = "meeting",
    ) -> dict[str, Any]:
        """Add a recurring join. days: mon..sun; time: HH:MM in the given IANA timezone."""
        entry = ScheduleEntry.model_validate(
            {
                "name": name,
                "days": days,
                "time": time,
                "tz": tz,
                "platform": platform,
                "target": url,
                "mode": mode,
            }
        )
        scheduler.add(entry)
        return entry.model_dump()

    @mcp.tool()
    async def remove_schedule(name: str) -> bool:
        """Remove a recurring join added at runtime."""
        return scheduler.remove(name)

    return mcp
