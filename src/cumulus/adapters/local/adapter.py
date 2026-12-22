"""Local adapter: talk to the persona from your own browser (ARCHITECTURE §2).

Serves `web/apps/local-client` on localhost plus one WebSocket that speaks the
same protocol as the in-page meeting bridge. The page captures your microphone
and renders the avatar, so the whole pipeline runs without any meeting app.

Security: binds 127.0.0.1 only, rejects WebSocket connections from any other
origin (cross-site WebSocket hijacking), requires a one-time token sent as the
first frame (the page reads it from the URL fragment, which never reaches
servers or logs), and accepts a single client at a time.
"""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import json
import logging
import secrets
from collections.abc import AsyncIterator
from pathlib import Path
from urllib.parse import urlencode

import uvicorn
from starlette.applications import Starlette
from starlette.routing import Mount, WebSocketRoute
from starlette.staticfiles import StaticFiles
from starlette.websockets import WebSocket, WebSocketDisconnect, WebSocketState

from cumulus.adapters.base import (
    AdapterCapabilities,
    AdapterClosedError,
    AdapterEvent,
    AudioFrames,
    Joined,
    Left,
    MeetingTarget,
    ParticipantsChanged,
    PcmChunk,
)
from cumulus.adapters.pagemessages import say_messages, to_event
from cumulus.avatar.controller import AvatarSnapshot
from cumulus.core.log import event
from cumulus.core.queue import EventQueue
from cumulus.protocol import bridge

log = logging.getLogger(__name__)

AUTH_TIMEOUT_S = 5.0
MAX_PENDING_AUTH = 4
MAX_MESSAGES_PER_S = 200
SAY_CHUNK_BYTES = 9600


class LocalAdapter:
    capabilities = AdapterCapabilities(
        video_out=True, per_participant_audio=True, active_speaker=False
    )

    def __init__(
        self,
        static_dir: Path,
        port: int,
        user_name: str = "You",
        palette: str = "",
        connect_timeout_s: float = 600.0,
    ) -> None:
        self._static = static_dir
        self._port = port
        self._user = user_name
        self._palette = palette
        self._connect_timeout = connect_timeout_s
        self._token = secrets.token_urlsafe(24)
        self._events: EventQueue[AdapterEvent] = EventQueue(
            600, droppable=lambda e: isinstance(e, AudioFrames)
        )
        self._ws: WebSocket | None = None
        self._connected = asyncio.Event()
        self._server: uvicorn.Server | None = None
        self._serve_task: asyncio.Task[None] | None = None
        self._left = False
        self._pending_auth = 0
        self.rejected_messages = 0

    @property
    def url(self) -> str:
        """Open this in a browser on the same machine."""
        fragment = urlencode(
            {"token": self._token, **({"palette": self._palette} if self._palette else {})}
        )
        return f"http://127.0.0.1:{self._port}/#{fragment}"

    def events(self) -> AsyncIterator[AdapterEvent]:
        return aiter(self._events)

    async def join(self, target: MeetingTarget) -> None:
        if not (self._static / "index.html").exists():
            raise FileNotFoundError(f"local client not built: {self._static} (make web-build)")
        app = Starlette(
            routes=[
                WebSocketRoute("/ws", self._ws_endpoint),
                Mount("/", StaticFiles(directory=self._static, html=True)),
            ]
        )
        self._server = uvicorn.Server(
            uvicorn.Config(
                app,
                host="127.0.0.1",
                port=self._port,
                log_config=None,
                access_log=False,
                server_header=False,
            )
        )
        self._serve_task = asyncio.create_task(self._server.serve(), name="local-client")
        event(log, "local client ready: open the URL printed below", port=self._port)
        print(f"\n  Talk to the persona: {self.url}\n", flush=True)
        try:
            await asyncio.wait_for(self._connected.wait(), timeout=self._connect_timeout)
        except TimeoutError:
            await self._stop_server()
            raise
        self._events.put(Joined())
        self._events.put(ParticipantsChanged((self._user,)))

    async def _ws_endpoint(self, ws: WebSocket) -> None:
        origin = ws.headers.get("origin", "")
        if origin not in {f"http://127.0.0.1:{self._port}", f"http://localhost:{self._port}"}:
            await ws.close(code=4403)
            return
        if self._ws is not None or self._pending_auth >= MAX_PENDING_AUTH:
            await ws.close(code=4409)  # one client at a time, few pending handshakes
            return
        self._pending_auth += 1
        try:
            await ws.accept()
            token = await asyncio.wait_for(ws.receive_text(), timeout=AUTH_TIMEOUT_S)
        except (TimeoutError, WebSocketDisconnect):
            await _close(ws, 4401)
            return
        finally:
            self._pending_auth -= 1
        if not hmac.compare_digest(token.encode(), self._token.encode()):
            await _close(ws, 4401)
            return
        if self._has_client():  # another client authenticated while we awaited
            await _close(ws, 4409)
            return
        self._ws = ws
        self._connected.set()
        self._events.put(ParticipantsChanged((self._user,)))
        window, count = 0.0, 0
        try:
            while True:
                raw = await ws.receive_text()
                now = asyncio.get_running_loop().time()
                if now - window >= 1.0:
                    window, count = now, 0
                count += 1
                if count > MAX_MESSAGES_PER_S:
                    self.rejected_messages += 1
                    continue
                try:
                    msg = bridge.parse_page_message(raw)
                except bridge.BridgeError:
                    self.rejected_messages += 1
                    continue
                mapped = to_event(msg, participant=self._user)
                if mapped is not None:
                    self._events.put(mapped)
        except WebSocketDisconnect:
            pass
        finally:
            self._ws = None
            if not self._left:
                self._events.put(ParticipantsChanged(()))

    def _has_client(self) -> bool:
        return self._ws is not None

    async def leave(self) -> None:
        if self._ws is not None:
            await _close(self._ws, 1000)
        if not self._left:
            self._left = True
            self._events.put(Left("requested"))
            self._events.close()
        await self._stop_server()

    async def _stop_server(self) -> None:
        if self._server is not None:
            self._server.should_exit = True
        if self._serve_task is not None:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(self._serve_task, timeout=5)
            self._serve_task = None

    async def _send(self, message: dict[str, object]) -> None:
        ws = self._ws
        if ws is None or self._left:
            raise AdapterClosedError("no local client connected")
        try:
            await ws.send_text(json.dumps(message))
        except (RuntimeError, WebSocketDisconnect) as exc:
            raise AdapterClosedError("local client went away") from exc

    async def play_audio(self, chunk: PcmChunk) -> None:
        for msg in say_messages(
            chunk.pcm, chunk.rate, chunk.utterance_id, chunk.seq, chunk.last, SAY_CHUNK_BYTES
        ):
            await self._send(msg)

    async def flush_audio(self) -> None:
        await self._send({"t": "flush"})

    async def pause_audio(self) -> None:
        await self._send({"t": "pause"})

    async def resume_audio(self) -> None:
        await self._send({"t": "resume"})

    async def show_avatar(self, snapshot: AvatarSnapshot) -> None:
        with contextlib.suppress(AdapterClosedError):
            await self._send(snapshot.to_message())

    async def set_palette(self, name: str) -> None:
        """Change the avatar's colors live (a catalog palette name)."""
        await self._send({"t": "palette", "name": name})


async def _close(ws: WebSocket, code: int) -> None:
    if ws.application_state != WebSocketState.DISCONNECTED:
        with contextlib.suppress(Exception):
            await ws.close(code=code)
