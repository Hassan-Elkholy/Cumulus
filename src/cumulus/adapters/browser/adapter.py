"""Generic browser adapter: joins web meeting apps with a real Chromium (ADR-0003).

Platform knowledge (URLs, selectors, how to read participants) lives in a
small `PlatformDriver`. This class owns the browser, the injected media bridge,
validation of everything the page sends, and the event stream.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import stat
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from playwright.async_api import (
    BrowserContext,
    Page,
    Playwright,
    async_playwright,
)

from cumulus.adapters.base import (
    ActiveSpeakers,
    AdapterCapabilities,
    AdapterClosedError,
    AdapterError,
    AdapterEvent,
    AudioFrames,
    Joined,
    Left,
    MeetingTarget,
    MicState,
    ParticipantsChanged,
    PcmChunk,
)
from cumulus.adapters.browser.navigator import Navigator, goal_of
from cumulus.adapters.browser.probe import probe as probe_page
from cumulus.adapters.pagemessages import say_messages, to_event
from cumulus.avatar.controller import AvatarSnapshot
from cumulus.core.log import event
from cumulus.core.queue import EventQueue
from cumulus.protocol import bridge

log = logging.getLogger(__name__)

BINDING = "__cumulusBridge"
RECEIVE_JS = "m => window.__cumulus && window.__cumulus.receive(m)"
MAX_PAGE_MESSAGES_PER_S = 400
MAX_PAGE_BYTES_PER_S = 2 * 1024 * 1024
POLL_INTERVAL_S = 0.3
# Other people's video, hidden as it appears (style properties, not a <style> tag, so
# a strict CSP can't block it). Hidden elements aren't drawn, and apps that adapt
# streams to visibility stop sending them.
HIDE_VIDEO_JS = """(() => {
  const hide = (root) => {
    for (const v of root.querySelectorAll ? root.querySelectorAll("video") : []) {
      v.style.setProperty("display", "none", "important");
    }
  };
  const start = () => {
    hide(document);
    new MutationObserver((muts) => {
      for (const m of muts) for (const n of m.addedNodes) {
        if (n.nodeName === "VIDEO") n.style.setProperty("display", "none", "important");
        else if (n.querySelectorAll) hide(n);
      }
    }).observe(document.documentElement, { childList: true, subtree: true });
  };
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start);
  else start();
})();"""
MIC_LIVE_JS = "() => window.__cumulus?.micLive?.() ?? null"
# Out of the call this long before counting as removed: platforms move people
# between calls (someone pulls the persona into a conversation) with a gap between.
AWAY_GRACE_S = 8.0
NOTICE_POLL_S = 3.0
SAY_CHUNK_BYTES = 9600  # 200 ms at 24 kHz PCM16 per bridge message

CHROME_ARGS = (
    "--autoplay-policy=no-user-gesture-required",
    "--use-fake-ui-for-media-stream",  # never block on a permission prompt
    "--use-angle=swiftshader",  # CPU WebGL for the avatar on GPU-less hosts
    "--enable-unsafe-swiftshader",
    "--disable-features=MediaSessionService,Translate",
    "--no-first-run",
    "--no-default-browser-check",
)


class PlatformDriver(Protocol):
    """Everything platform-specific about a web meeting app."""

    platform: str
    capabilities: AdapterCapabilities

    async def join(self, page: Page, target: MeetingTarget) -> None:
        """Navigate and get into the meeting; return when in. Raise on failure."""
        ...

    async def leave(self, page: Page) -> None: ...

    async def in_meeting(self, page: Page) -> bool: ...

    async def participants(self, page: Page) -> list[str]:
        """Display names of everyone else in the meeting."""
        ...

    async def active_speakers(self, page: Page) -> list[str]: ...

    # Optional:
    #   async def settle(self, page) -> None: back in a call after a move (camera on…)
    #   async def stream_names(self, page) -> dict[str, str]: audio track id → name
    #   async def notices(self, page) -> list[str]: pop-ups now showing (e.g. an incoming
    #       call), as short structural labels, never their free text; accepts what
    #       the platform's config says to accept


@dataclass(frozen=True, slots=True)
class BrowserOptions:
    inject_script: Path
    profile_dir: Path
    executable: Path | None = None
    headless: bool = True
    width: int = 1280
    height: int = 800
    extra_args: tuple[str, ...] = field(default_factory=tuple)
    video: tuple[int, int, int] = (640, 480, 24)  # camera width, height, fps
    palette: str = ""  # avatar color scheme; empty = the renderer's default
    hide_incoming_video: bool = False  # see BrowserSettings


class BrowserAdapter:
    def __init__(
        self, driver: PlatformDriver, options: BrowserOptions, navigator: Navigator | None = None
    ) -> None:
        self._driver = driver
        self._opt = options
        self._navigator = navigator  # joins meetings described in words (?goal=…)
        self._events: EventQueue[AdapterEvent] = EventQueue(
            maxsize=600, droppable=lambda e: isinstance(e, AudioFrames)
        )
        self._pw: Playwright | None = None
        self._context: BrowserContext | None = None
        self._page: Page | None = None
        self._poller: asyncio.Task[None] | None = None
        self._left = False
        self._rate_window = (0.0, 0, 0)  # (window start, messages, bytes)
        self.rejected_messages = 0
        self._stream_names: dict[str, str] = {}  # audio track id → participant

    @property
    def capabilities(self) -> AdapterCapabilities:
        return self._driver.capabilities

    def events(self) -> AsyncIterator[AdapterEvent]:
        return aiter(self._events)

    # -- lifecycle -------------------------------------------------------------

    async def join(self, target: MeetingTarget) -> None:
        if self._page is not None:
            raise RuntimeError("already joined")
        script = self._opt.inject_script.read_text(encoding="utf-8")
        _ensure_private_dir(self._opt.profile_dir)
        self._pw = await async_playwright().start()
        try:
            self._context = await self._pw.chromium.launch_persistent_context(
                user_data_dir=str(self._opt.profile_dir),
                executable_path=str(self._opt.executable) if self._opt.executable else None,
                headless=self._opt.headless,
                args=[*CHROME_ARGS, *self._opt.extra_args],
                viewport={"width": self._opt.width, "height": self._opt.height},
                # Never bypass the page's CSP: the browser is signed in, and CSP is what
                # protects that session from injected content. Where CSP blocks the
                # blob: capture worklet, the bridge falls back to a ScriptProcessor.
                bypass_csp=False,
                permissions=["camera", "microphone"],
            )
            await self._context.expose_binding(BINDING, self._on_page_message)
            width, height, fps = (int(x) for x in self._opt.video)
            prelude = json.dumps(
                {"width": width, "height": height, "fps": fps, "palette": self._opt.palette}
            )
            await self._context.add_init_script(
                script=f"globalThis.__cumulusVideo={prelude};\n{script}"
            )
            if self._opt.hide_incoming_video:
                await self._context.add_init_script(script=HIDE_VIDEO_JS)
            self._page = (
                self._context.pages[0] if self._context.pages else await self._context.new_page()
            )
            self._page.on("close", lambda _: self._mark_left("disconnected"))
            goal = goal_of(target.url)
            if goal:
                await self._join_by_words(self._page, target, goal)
            else:
                await self._driver.join(self._page, target)
        except BaseException:
            await self._snapshot_failure()
            await self._shutdown()
            raise
        self._events.put(Joined())
        self._poller = asyncio.create_task(self._poll_dom(), name=f"{self._driver.platform}-dom")
        event(log, "joined meeting", platform=self._driver.platform)

    async def _join_by_words(self, page: Page, target: MeetingTarget, goal: str) -> None:
        open_app = getattr(self._driver, "open_app", None)
        if self._navigator is None or open_app is None:
            raise RuntimeError(f"{self._driver.platform} can't join a meeting described in words")

        async def reopen() -> None:
            await open_app(page, target)

        await reopen()
        await self._navigator.reach(page, self._driver, self._driver.platform, goal, reopen)  # type: ignore[arg-type]
        after = getattr(self._driver, "after_join", None)
        if after is not None:
            await after(page)

    async def _snapshot_failure(self) -> None:
        """Keep a screenshot of a failed join (owner-only, next to the profile) to
        see what the page showed. Overwritten each time; never fails the caller."""
        if self._page is None:
            return
        path = self._opt.profile_dir.parent / f"{self._driver.platform}-join-failed.png"
        with contextlib.suppress(Exception):
            await self._page.screenshot(path=str(path), timeout=5000)
            path.chmod(0o600)
            event(log, "join failed; screenshot saved", logging.WARNING, path=str(path))

    async def leave(self) -> None:
        if self._page is not None and not self._left:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(self._driver.leave(self._page), timeout=10)
        self._mark_left("requested")
        await self._shutdown()

    def _mark_left(self, reason: str) -> None:
        if not self._left:
            self._left = True
            self._events.put(Left(reason))
            self._events.close()
            event(log, "left meeting", platform=self._driver.platform, reason=reason)

    async def _shutdown(self) -> None:
        if self._poller is not None:
            self._poller.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._poller
            self._poller = None
        if self._context is not None:
            with contextlib.suppress(Exception):
                await self._context.close()
            self._context = None
        if self._pw is not None:
            with contextlib.suppress(Exception):
                await self._pw.stop()
            self._pw = None
        self._page = None

    # -- outputs ---------------------------------------------------------------

    async def play_audio(self, chunk: PcmChunk) -> None:
        page = self._require_page()
        for msg in say_messages(
            chunk.pcm, chunk.rate, chunk.utterance_id, chunk.seq, chunk.last, SAY_CHUNK_BYTES
        ):
            await page.evaluate(RECEIVE_JS, msg)

    async def flush_audio(self) -> None:
        await self._require_page().evaluate(RECEIVE_JS, {"t": "flush"})

    async def pause_audio(self) -> None:
        """Hold the voice where it is; `resume_audio` carries on from the same spot."""
        await self._require_page().evaluate(RECEIVE_JS, {"t": "pause"})

    async def resume_audio(self) -> None:
        await self._require_page().evaluate(RECEIVE_JS, {"t": "resume"})

    async def set_palette(self, name: str) -> None:
        """Change the avatar's colors live (a catalog palette name)."""
        page = self._require_page()
        await page.evaluate(RECEIVE_JS, {"t": "palette", "name": name})

    async def show_avatar(self, snapshot: AvatarSnapshot) -> None:
        if self._page is None or self._left:
            return  # avatar updates are best-effort
        with contextlib.suppress(Exception):
            await self._page.evaluate(RECEIVE_JS, snapshot.to_message())

    def _require_page(self) -> Page:
        if self._page is None or self._left:
            raise AdapterClosedError("not in a meeting")
        return self._page

    # -- inputs ----------------------------------------------------------------

    def _on_page_message(self, _source: Any, raw: object) -> None:
        """Playwright binding callback: untrusted input from the page."""
        if not isinstance(raw, str) or not self._within_rate(len(raw)):
            self.rejected_messages += 1
            return
        try:
            msg = bridge.parse_page_message(raw)
        except bridge.BridgeError as exc:
            self.rejected_messages += 1
            event(log, "bridge message rejected", logging.DEBUG, error=str(exc))
            return
        stream = getattr(msg, "stream", None)
        mapped = to_event(msg, self._stream_names.get(stream) if stream else None)
        if mapped is not None:
            self._events.put(mapped)

    def _within_rate(self, size: int) -> bool:
        """Message-count and byte budget per second for everything the page sends."""
        window_start, count, used = self._rate_window
        now = time.monotonic()
        if now - window_start >= 1.0:
            window_start, count, used = now, 0, 0
        self._rate_window = (window_start, count + 1, used + size)
        return count < MAX_PAGE_MESSAGES_PER_S and used + size <= MAX_PAGE_BYTES_PER_S

    async def unmute_mic(self) -> bool:
        """Switch the meeting app's mic back on (someone in the call muted it)."""
        unmute = getattr(self._driver, "unmute", None)
        if self._page is None or unmute is None:
            return False
        return bool(await unmute(self._page))

    async def probe(self) -> dict[str, object]:
        """A read-only look at the page's controls and media, for finding selectors."""
        if self._page is None:
            return {}
        return await probe_page(self._page)

    async def tiles(self) -> list[dict[str, object]]:
        """The call tiles' style chains, for checking the speaking highlight."""
        tiles = getattr(self._driver, "tiles", None)
        if self._page is None or tiles is None:
            return []
        return list(await tiles(self._page))

    async def _poll_dom(self) -> None:
        """Watch participants, speakers and whether we are still in the meeting."""
        last_people: tuple[str, ...] | None = None
        seen_speaker = False
        last_speakers: tuple[str, ...] | None = None
        last_mic: bool | None = None
        away_since: float | None = None
        next_notices = 0.0
        seen_notices: set[str] = set()
        settle = getattr(self._driver, "settle", None)
        notices = getattr(self._driver, "notices", None)
        names_of = getattr(self._driver, "stream_names", None)
        page = self._page
        assert page is not None
        while not self._left:
            try:
                now = time.monotonic()
                if notices is not None and now >= next_notices:
                    next_notices = now + NOTICE_POLL_S
                    current = set(await notices(page))
                    for label in sorted(current - seen_notices):
                        event(log, "page notice", platform=self._driver.platform, notice=label)
                    seen_notices = current
                    if names_of is not None:
                        names = await names_of(page)
                        if names != self._stream_names:
                            self._stream_names = names
                            event(
                                log,
                                "voices matched to people",
                                platform=self._driver.platform,
                                matched=len(set(names.values())),
                            )
                if not await self._driver.in_meeting(page):
                    if away_since is None:
                        away_since = now
                        event(log, "out of the call; waiting to see if it was a move")
                    elif now - away_since >= AWAY_GRACE_S:
                        self._mark_left("kicked")
                        return
                    await asyncio.sleep(POLL_INTERVAL_S)
                    continue
                if away_since is not None:
                    away_since = None
                    event(log, "back in a call (moved)", platform=self._driver.platform)
                    if settle is not None:
                        await settle(page)
                mic = await page.evaluate(MIC_LIVE_JS)
                if isinstance(mic, bool) and mic != last_mic:
                    last_mic = mic
                    self._events.put(MicState(mic))
                people = tuple(await self._driver.participants(page))
                if people != last_people:
                    last_people = people
                    self._events.put(ParticipantsChanged(people))
                if self._driver.capabilities.active_speaker:
                    speakers = tuple(await self._driver.active_speakers(page))
                    if speakers != last_speakers:
                        if speakers and not seen_speaker:
                            seen_speaker = True
                            event(log, "speaking highlight seen", platform=self._driver.platform)
                        last_speakers = speakers
                        self._events.put(ActiveSpeakers(speakers))
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if page.is_closed():
                    self._mark_left("disconnected")
                    return
                self._events.put(AdapterError("dom-poll", type(exc).__name__))
            await asyncio.sleep(POLL_INTERVAL_S)


def _ensure_private_dir(path: Path) -> None:
    """Browser profiles hold session cookies: owner-only (SECURITY_MODEL)."""
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    mode = stat.S_IMODE(path.stat().st_mode)
    if mode & 0o077:
        path.chmod(0o700)
