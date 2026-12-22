"""Contract suite for the browser adapter, against the mock meeting app.

Drives a real headless Chromium with the injected media bridge. Needs system
Chrome and the built web assets (`make web-build`).
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import http.server
import math
import shutil
import struct
import threading
from collections.abc import AsyncIterator, Iterator
from pathlib import Path

import pytest

from cumulus.adapters.base import (
    ActiveSpeakers,
    AdapterError,
    AdapterEvent,
    AudioFrames,
    Joined,
    Left,
    MeetingTarget,
    ParticipantsChanged,
    PcmChunk,
    Playback,
)
from cumulus.adapters.browser.adapter import BrowserAdapter, BrowserOptions
from cumulus.adapters.mock.driver import MockMeetingDriver
from cumulus.avatar.controller import AvatarSnapshot

ROOT = Path(__file__).resolve().parents[2]
MOCK_DIST = ROOT / "web/apps/mock-meeting/dist"
INJECT = ROOT / "web/packages/inject/dist/inject.js"
CHROME = shutil.which("google-chrome") or shutil.which("chromium")

pytestmark = [
    pytest.mark.browser,
    pytest.mark.skipif(CHROME is None, reason="system Chrome not found"),
    pytest.mark.skipif(
        not (MOCK_DIST.exists() and INJECT.exists()), reason="web assets not built (make web-build)"
    ),
]


@pytest.fixture(scope="module")
def mock_url() -> Iterator[str]:
    handler = functools.partial(_QuietHandler, directory=str(MOCK_DIST))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}/index.html?room=standup"
    server.shutdown()


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:
        pass


class _StrictCspHandler(_QuietHandler):
    """Serves the mock meeting under a strict CSP: no blob: workers or worklets."""

    def end_headers(self) -> None:
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; script-src 'self'; worker-src 'self'; "
            "connect-src 'self'; media-src 'self' blob: mediastream:",
        )
        super().end_headers()


@pytest.fixture(scope="module")
def strict_csp_url() -> Iterator[str]:
    handler = functools.partial(_StrictCspHandler, directory=str(MOCK_DIST))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}/index.html?room=csp"
    server.shutdown()


class Recorder:
    """Collects adapter events in the background so tests can wait on conditions."""

    def __init__(self, adapter: BrowserAdapter) -> None:
        self.events: list[AdapterEvent] = []
        self._task = asyncio.create_task(self._run(adapter))

    async def _run(self, adapter: BrowserAdapter) -> None:
        async for ev in adapter.events():
            self.events.append(ev)

    async def wait_for(self, pred: object, within: float = 10.0, after: int = 0) -> AdapterEvent:
        """The first event (from index `after`) that matches."""
        assert callable(pred)
        deadline = asyncio.get_running_loop().time() + within
        while asyncio.get_running_loop().time() < deadline:
            for ev in self.events[after:]:
                if pred(ev):
                    return ev
            await asyncio.sleep(0.05)
        kinds: dict[str, int] = {}
        for ev in self.events:
            kinds[type(ev).__name__] = kinds.get(type(ev).__name__, 0) + 1
        other = [e for e in self.events if not isinstance(e, AudioFrames)][-8:]
        raise AssertionError(f"timed out; event counts {kinds}; last non-audio: {other}")


@pytest.fixture
async def joined(tmp_path: Path, mock_url: str) -> AsyncIterator[tuple[BrowserAdapter, Recorder]]:
    adapter = BrowserAdapter(
        MockMeetingDriver(),
        BrowserOptions(
            inject_script=INJECT,
            profile_dir=tmp_path / "profile",
            executable=Path(CHROME) if CHROME else None,
        ),
    )
    await adapter.join(MeetingTarget(platform="mock", url=mock_url, display_name="Test Bot"))
    recorder = Recorder(adapter)
    try:
        yield adapter, recorder
    finally:
        await adapter.leave()


def _rms(pcm: bytes) -> float:
    n = len(pcm) // 2
    samples = struct.unpack(f"<{n}h", pcm[: n * 2])
    return math.sqrt(sum(s * s for s in samples) / max(1, n)) / 32768


def _tone(seconds: float, rate: int = 24000, freq: float = 330.0) -> bytes:
    n = int(seconds * rate)
    return struct.pack(
        f"<{n}h", *(int(12000 * math.sin(2 * math.pi * freq * i / rate)) for i in range(n))
    )


async def test_join_reports_participants(joined: tuple[BrowserAdapter, Recorder]) -> None:
    _, rec = joined
    await rec.wait_for(lambda e: isinstance(e, Joined))
    ev = await rec.wait_for(lambda e: isinstance(e, ParticipantsChanged) and len(e.names) == 2)
    assert isinstance(ev, ParticipantsChanged)
    assert set(ev.names) == {"Ana", "Sam"}


def test_profile_dir_is_private(tmp_path: Path) -> None:
    from cumulus.adapters.browser.adapter import _ensure_private_dir

    loose = tmp_path / "loose"
    loose.mkdir(mode=0o755)
    _ensure_private_dir(loose)
    assert loose.stat().st_mode & 0o077 == 0


async def test_hears_each_participant_and_sees_speaker(
    joined: tuple[BrowserAdapter, Recorder],
) -> None:
    adapter, rec = joined
    page = adapter._page
    assert page is not None
    await page.evaluate("window.mockMeeting.speak('Ana', 1.2)")
    spk = await rec.wait_for(lambda e: isinstance(e, ActiveSpeakers) and e.names == ("Ana",))
    assert isinstance(spk, ActiveSpeakers)
    loud = await rec.wait_for(lambda e: isinstance(e, AudioFrames) and _rms(e.pcm) > 0.05)
    assert isinstance(loud, AudioFrames)
    assert len(loud.pcm) == 3200, "100 ms of 16 kHz PCM16 per frame"
    streams = {e.stream_id for e in rec.events if isinstance(e, AudioFrames)}
    assert len(streams) >= 2, "one stream per remote participant"


async def test_voice_and_video_reach_the_other_side(
    joined: tuple[BrowserAdapter, Recorder],
) -> None:
    adapter, rec = joined
    page = adapter._page
    assert page is not None
    await adapter.show_avatar(
        AvatarSnapshot(
            seq=1,
            base="speaking",
            emotion="happy",
            emotion_ttl_ms=5000,
            trick=None,
            trick_seq=0,
            trick_remaining_ms=0,
        )
    )
    await adapter.play_audio(PcmChunk(_tone(1.0), 24000, "u1", 0, last=True))
    await rec.wait_for(lambda e: isinstance(e, Playback) and e.playing)
    # Poll instead of a fixed sleep: on a CPU renderer the first frames wait for
    # shader compilation, and that start-up time is not what this test is about.
    stats: dict[str, object] = {}
    for _ in range(50):
        await asyncio.sleep(0.1)
        stats = await page.evaluate("window.mockMeeting.stats()")
        if stats["videoFrames"] > 5:
            break
    assert stats["audioPeak"] > 0.05, stats
    assert stats["videoFrames"] > 5, stats
    assert stats["videoWidth"] == 640, stats
    await rec.wait_for(lambda e: isinstance(e, Playback) and not e.playing, within=5)


async def test_pause_holds_the_voice_and_resume_carries_on(
    joined: tuple[BrowserAdapter, Recorder],
) -> None:
    adapter, rec = joined

    def playing(on: bool) -> object:
        return lambda e: isinstance(e, Playback) and e.playing is on

    n = len(rec.events)
    await adapter.play_audio(PcmChunk(_tone(1.5), 24000, "held", 0, last=True))
    await rec.wait_for(playing(True), after=n)
    await asyncio.sleep(0.4)
    n = len(rec.events)
    await adapter.pause_audio()
    await rec.wait_for(playing(False), within=2, after=n)
    await asyncio.sleep(1.5)  # longer than what was left: held, not played out
    assert not any(isinstance(e, Playback) and e.playing for e in rec.events[n:])
    loop = asyncio.get_running_loop()
    resumed = loop.time()
    n = len(rec.events)
    await adapter.resume_audio()
    await rec.wait_for(playing(True), within=2, after=n)
    n = len(rec.events)
    await rec.wait_for(playing(False), within=4, after=n)
    rest = loop.time() - resumed
    assert 0.7 < rest < 1.8, f"the remaining ~1.1 s played after resume, took {rest:.2f}s"


async def test_flush_stops_the_voice(joined: tuple[BrowserAdapter, Recorder]) -> None:
    adapter, rec = joined
    await adapter.play_audio(PcmChunk(_tone(5.0), 24000, "long", 0, last=True))
    await rec.wait_for(lambda e: isinstance(e, Playback) and e.playing)
    await adapter.flush_audio()
    await rec.wait_for(lambda e: isinstance(e, Playback) and not e.playing, within=2)


async def test_rejects_junk_from_the_page(joined: tuple[BrowserAdapter, Recorder]) -> None:
    adapter, rec = joined
    page = adapter._page
    assert page is not None
    before = adapter.rejected_messages
    n_events = len(rec.events)
    await page.evaluate(
        """async () => {
          await window.__cumulusBridge('{"t":"exec","code":"x"}');
          await window.__cumulusBridge('not json');
          await window.__cumulusBridge(42);
        }"""
    )
    await asyncio.sleep(0.2)
    assert adapter.rejected_messages - before == 3
    assert not any(
        type(e).__name__
        not in ("AudioFrames", "ActiveSpeakers", "ParticipantsChanged", "RenderStats", "MicState")
        for e in rec.events[n_events:]
    )


async def test_kicked_ends_the_stream(joined: tuple[BrowserAdapter, Recorder]) -> None:
    adapter, rec = joined
    page = adapter._page
    assert page is not None
    await page.evaluate("window.mockMeeting.kick()")
    ev = await rec.wait_for(lambda e: isinstance(e, Left))
    assert isinstance(ev, Left)
    assert ev.reason == "kicked"
    await adapter.leave()  # idempotent after being kicked
    with contextlib.suppress(Exception):
        await adapter.flush_audio()


def _beeps(seconds: float, rate: int = 24000) -> bytes:
    """Word-like bursts: a loudness envelope that varies like speech."""
    out = b""
    while len(out) < seconds * rate * 2:
        out += _tone(0.18, rate, 300.0) + b"\x00\x00" * int(0.07 * rate)
    return out


async def test_own_voice_looped_back_is_ignored(joined: tuple[BrowserAdapter, Recorder]) -> None:
    """The mock measures our output on a receiving peer in the same page: that is our echo.
    It is skipped while we speak, but the stream is not dropped: in a real call it is
    a person whose speakers leak our voice, and they must be heard once we stop."""
    adapter, rec = joined
    await adapter.play_audio(PcmChunk(_beeps(3.5), 24000, "echo-test", 0, last=True))
    flagged = await rec.wait_for(
        lambda e: isinstance(e, AdapterError) and e.where == "echo", within=8
    )
    assert isinstance(flagged, AdapterError)
    assert "skipped while we speak" in flagged.message


async def test_hears_under_a_strict_csp(tmp_path: Path, strict_csp_url: str) -> None:
    """A page that forbids blob: worklets still gets heard (ScriptProcessor fallback)."""
    adapter = BrowserAdapter(
        MockMeetingDriver(),
        BrowserOptions(
            inject_script=INJECT,
            profile_dir=tmp_path / "profile",
            executable=Path(CHROME) if CHROME else None,
        ),
    )
    await adapter.join(MeetingTarget(platform="mock", url=strict_csp_url, display_name="Bot"))
    rec = Recorder(adapter)
    try:
        page = adapter._page
        assert page is not None
        await page.evaluate("window.mockMeeting.speak('Ana', 1.2)")
        fell_back = await rec.wait_for(
            lambda e: isinstance(e, AdapterError) and e.where == "worklet"
        )
        assert isinstance(fell_back, AdapterError)
        loud = await rec.wait_for(lambda e: isinstance(e, AudioFrames) and _rms(e.pcm) > 0.05)
        assert isinstance(loud, AudioFrames)
    finally:
        await adapter.leave()


async def test_camera_size_comes_from_config_and_leaves_no_global(
    tmp_path: Path, mock_url: str
) -> None:
    adapter = BrowserAdapter(
        MockMeetingDriver(),
        BrowserOptions(
            inject_script=INJECT,
            profile_dir=tmp_path / "profile",
            executable=Path(CHROME) if CHROME else None,
            video=(480, 360, 15),
        ),
    )
    await adapter.join(MeetingTarget(platform="mock", url=mock_url, display_name="Bot"))
    try:
        page = adapter._page
        assert page is not None
        await asyncio.sleep(1.5)
        stats = await page.evaluate("window.mockMeeting.stats()")
        assert stats["videoWidth"] == 480, stats
        assert await page.evaluate("typeof globalThis.__cumulusVideo") == "undefined"
    finally:
        await adapter.leave()


async def test_incoming_video_can_be_hidden(tmp_path: Path, mock_url: str) -> None:
    adapter = BrowserAdapter(
        MockMeetingDriver(),
        BrowserOptions(
            inject_script=INJECT,
            profile_dir=tmp_path / "profile",
            executable=Path(CHROME) if CHROME else None,
            hide_incoming_video=True,
        ),
    )
    await adapter.join(MeetingTarget(platform="mock", url=mock_url, display_name="Bot"))
    try:
        page = adapter._page
        assert page is not None
        await page.evaluate(
            "() => { const v = document.createElement('video'); v.id = 'late';"
            " document.body.appendChild(v); }"
        )
        await page.wait_for_timeout(200)
        shown = await page.evaluate(
            "() => [...document.querySelectorAll('video')]"
            ".filter((v) => getComputedStyle(v).display !== 'none').length"
        )
        assert shown == 0
        # Hearing is untouched: the audio taps don't depend on the video elements.
        rec = Recorder(adapter)
        await page.evaluate("window.mockMeeting.speak('Ana', 1.0)")
        loud = await rec.wait_for(lambda e: isinstance(e, AudioFrames) and _rms(e.pcm) > 0.05)
        assert isinstance(loud, AudioFrames)
    finally:
        await adapter.leave()
