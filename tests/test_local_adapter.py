from __future__ import annotations

import asyncio
import base64
import json
import socket
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
import websockets

from cumulus.adapters.base import (
    AdapterEvent,
    AudioFrames,
    Joined,
    Left,
    MeetingTarget,
    ParticipantsChanged,
    PcmChunk,
)
from cumulus.adapters.local.adapter import LocalAdapter

TARGET = MeetingTarget("local", "http://127.0.0.1/local", "Nova")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port: int = s.getsockname()[1]
        return port


@pytest.fixture
async def adapter(tmp_path: Path) -> AsyncIterator[LocalAdapter]:
    (tmp_path / "index.html").write_text("<html>client</html>")
    a = LocalAdapter(tmp_path, free_port(), connect_timeout_s=10)
    yield a
    await a.leave()


async def connect(
    a: LocalAdapter, origin: str | None = None, token: str | None = None
) -> websockets.ClientConnection:
    port = a.url.split(":")[2].split("/")[0]
    ws = await websockets.connect(
        f"ws://127.0.0.1:{port}/ws",
        origin=origin or f"http://127.0.0.1:{port}",  # type: ignore[arg-type]
    )
    await ws.send(token if token is not None else a.url.split("#token=")[1])
    return ws


async def start(a: LocalAdapter) -> asyncio.Task[None]:
    task = asyncio.create_task(a.join(TARGET))
    for _ in range(100):
        await asyncio.sleep(0.02)
        try:
            with socket.create_connection(
                ("127.0.0.1", int(a.url.split(":")[2].split("/")[0])), 0.2
            ):
                break
        except OSError:
            continue
    return task


async def test_join_audio_and_voice_roundtrip(adapter: LocalAdapter) -> None:
    join = await start(adapter)
    ws = await connect(adapter)
    await asyncio.wait_for(join, 5)
    events: list[AdapterEvent] = []

    async def collect() -> None:
        async for e in adapter.events():
            events.append(e)  # noqa: PERF401 - the test inspects events while they arrive

    collector = asyncio.create_task(collect())
    pcm = base64.b64encode(b"\x01\x00" * 1600).decode()
    await ws.send(json.dumps({"t": "audio", "stream": "mic", "seq": 0, "pcm": pcm}))
    await ws.send(json.dumps({"t": "exec", "code": "x"}))  # rejected, not fatal
    await adapter.play_audio(PcmChunk(b"\x00\x00" * 100, 24000, "u1", 0, last=True))
    say = json.loads(await asyncio.wait_for(ws.recv(), 5))
    assert say["t"] == "say"
    assert say["last"] is True
    await asyncio.sleep(0.2)
    assert any(isinstance(e, Joined) for e in events)
    audio = [e for e in events if isinstance(e, AudioFrames)]
    assert audio
    assert audio[0].participant == "You"
    assert adapter.rejected_messages == 1
    await ws.close()
    await asyncio.sleep(0.2)
    assert any(isinstance(e, ParticipantsChanged) and e.names == () for e in events)
    await adapter.leave()
    await asyncio.wait_for(collector, 5)
    assert isinstance(events[-1], Left)


async def test_rejects_foreign_origin_bad_token_and_second_client(adapter: LocalAdapter) -> None:
    join = await start(adapter)
    with pytest.raises(websockets.InvalidStatus):
        await connect(adapter, origin="https://evil.example")
    bad = await connect(adapter, token="wrong")
    with pytest.raises(websockets.ConnectionClosed) as closed:
        await asyncio.wait_for(bad.recv(), 5)
    assert closed.value.rcvd is not None
    assert closed.value.rcvd.code == 4401
    assert not join.done(), "a bad token must not count as a connection"
    good = await connect(adapter)
    await asyncio.wait_for(join, 5)

    async def second_client() -> None:
        second = await connect(adapter)
        await asyncio.wait_for(second.recv(), 5)

    # A second client is refused (at the handshake, or right after it).
    with pytest.raises((websockets.InvalidStatus, websockets.ConnectionClosed)):
        await second_client()
    await good.close()


async def test_missing_client_build_is_reported(tmp_path: Path) -> None:
    a = LocalAdapter(tmp_path / "nope", free_port())
    with pytest.raises(FileNotFoundError, match="make web-build"):
        await a.join(TARGET)


def test_palette_rides_in_the_url_fragment(tmp_path: Path) -> None:
    from urllib.parse import parse_qs, urlsplit

    plain = urlsplit(LocalAdapter(tmp_path, 8999).url)
    assert set(parse_qs(plain.fragment)) == {"token"}
    themed = urlsplit(LocalAdapter(tmp_path, 8999, palette="mint").url)
    assert parse_qs(themed.fragment)["palette"] == ["mint"]
    assert themed.query == "", "nothing that reaches the server"
