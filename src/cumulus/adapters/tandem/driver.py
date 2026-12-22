"""Tandem (tandem.chat) web client driver.

STATUS: UNVERIFIED. Selectors below are placeholders written without access to
Tandem's DOM. Capture the real ones with `scripts/capture_dom.py` (see
docs/platforms/tandem.md) and put them in config under
`platforms.tandem.selectors`; no code change is needed.

Credentials come from the secret store and are typed straight into the login
form by Playwright. They never touch the page's JavaScript bridge or the logs.
"""

from __future__ import annotations

import contextlib
import logging
import re
from dataclasses import dataclass, fields
from urllib.parse import parse_qs, parse_qsl, urlencode, urlsplit, urlunsplit

from playwright.async_api import Page
from playwright.async_api import TimeoutError as PlaywrightTimeout
from pydantic import SecretStr

from cumulus.adapters.base import AdapterCapabilities, MeetingTarget
from cumulus.config.secrets import Secrets
from cumulus.config.settings import PlatformSettings
from cumulus.core.log import event

log = logging.getLogger(__name__)

# Whose voice is each remote audio track? Each media element on the page plays a
# stream; a track (or its stream) shown in a participant's tile carries their name.
STREAM_NAMES_JS = """([nameSel]) => {
  const out = {};
  const streamName = {};
  // the same id the capture uses for the track (see the inject script)
  const key = (id) => id.replace(/[^A-Za-z0-9_.:{}-]/g, "").slice(0, 64) || "track";
  const media = [...document.querySelectorAll("audio, video")];
  // Only the tile that holds this media element and exactly one name: an element
  // outside the tiles reaches a shared container first, and a guess there is a
  // wrong name (worse than "Someone").
  const nameNear = (el) => {
    for (let n = el, i = 0; n && i < 8; n = n.parentElement, i++) {
      const hits = [...n.querySelectorAll(nameSel)].filter((h) => h.innerText.trim());
      if (hits.length > 1) return null;
      if (hits.length === 1) return hits[0].innerText.trim().slice(0, 60);
    }
    return null;
  };
  for (const el of media) {
    const s = el.srcObject;
    if (!(s instanceof MediaStream)) continue;
    const name = nameNear(el);
    if (!name) continue;
    streamName[s.id] = name;
    for (const t of s.getTracks()) out[key(t.id)] = name;
  }
  for (const el of media) {
    const s = el.srcObject;
    if (!(s instanceof MediaStream) || !streamName[s.id]) continue;
    for (const t of s.getAudioTracks()) out[key(t.id)] ??= streamName[s.id];
  }
  return out;
}"""
# Who Tandem marks as speaking: the name in a tile drawn with a green outline,
# border or shadow (its active-speaker highlight). Best effort; the resolver learns
# which voice is whose from how this overlaps each audio track's speech.
SPEAKING_JS = """([nameSel]) => {
  const green = (css) => (css.match(/rgba?\\([^)]*\\)/g) || []).some((c) => {
    const [r, g, b, a = 1] = c.replace(/[^0-9.,]/g, "").split(",").map(Number);
    return a > 0.3 && g >= 120 && g > r * 1.4 && g > b * 1.2;
  });
  const out = new Set();
  for (const el of document.querySelectorAll(nameSel)) {
    const name = (el.innerText || "").trim();
    if (!name) continue;
    for (let n = el, i = 0; n && i < 7; n = n.parentElement, i++) {
      const s = getComputedStyle(n);
      const lines = [s.boxShadow, s.outlineStyle !== "none" ? s.outlineColor : "",
        s.borderTopStyle !== "none" && parseFloat(s.borderTopWidth) > 0 ? s.borderTopColor : ""];
      if (lines.some(green)) { out.add(name.slice(0, 60)); break; }
    }
  }
  return [...out];
}"""
# For checking the above against the real page: each call tile's style chain.
TILES_JS = """([nameSel]) => [...document.querySelectorAll(nameSel)].slice(0, 12).map((el) => {
  const chain = [];
  for (let n = el, i = 0; n && i < 7; n = n.parentElement, i++) {
    const s = getComputedStyle(n);
    chain.push({tag: n.tagName, cls: String(n.className).slice(0, 80),
      border: `${s.borderTopWidth} ${s.borderTopStyle} ${s.borderTopColor}`,
      outline: `${s.outlineStyle} ${s.outlineColor}`, shadow: s.boxShadow.slice(0, 120),
      data: [...n.attributes].filter((a) => a.name.startsWith("data-"))
        .map((a) => a.name + "=" + a.value.slice(0, 30))});
  }
  return {name: (el.innerText || "").trim().slice(0, 60), chain};
})"""
# Short texts along the top of the call area (the room's or table's title, buttons).
CALL_HEADER_JS = """() => [...document.querySelectorAll("body *")].filter((e) => {
    if (e.childElementCount !== 0) return false;
    const r = e.getBoundingClientRect();
    const t = (e.textContent || "").trim();
    return t && t.length <= 40 && r.top >= 0 && r.top < 120 && r.left > innerWidth * 0.25;
  }).map((e) => e.textContent.trim()).slice(0, 12).join(" | ")"""
LOGIN_STEP_TIMEOUT_MS = 15_000
JOIN_TIMEOUT_MS = 45_000


class TandemJoinError(RuntimeError):
    pass


def room_of(url: str) -> tuple[str, str | None]:
    """Split `https://tandem.chat/app/web?room=Daily scrum` into the page to open and
    the room to pick from its sidebar. Other links are opened as they are."""
    parts = urlsplit(url)
    rooms = parse_qs(parts.query).get("room")
    if not rooms or not rooms[0].strip():
        return url, None
    rest = urlencode([(k, v) for k, v in parse_qsl(parts.query) if k != "room"])
    return urlunsplit(parts._replace(query=rest)), rooms[0].strip()


def is_table(url: str) -> bool:
    """`https://tandem.chat/app/web?table[=<person>]`: sit at a team table (the one
    that person sits at, if named)."""
    return "table" in parse_qs(urlsplit(url).query, keep_blank_values=True)


def table_person(url: str) -> str:
    return (parse_qs(urlsplit(url).query, keep_blank_values=True).get("table") or [""])[0].strip()


@dataclass(frozen=True, slots=True)
class TandemSelectors:
    # present only when signed in (the sidebar's search); its absence means log in
    signed_in: str = 'input[placeholder="Search"]'
    # login (only if the persistent profile is not already signed in)
    login_email: str = 'input[type="email"]'
    login_password: str = 'input[type="password"]'  # noqa: S105 - a CSS selector
    login_submit: str = 'button[type="submit"]'
    # guest flow (meeting links opened without an account)
    guest_name: str = 'input[name="name"], input[placeholder*="name" i]'
    guest_join: str = 'button:has-text("Join")'
    # pre-join screen / room. Tandem (2026-11): a room is opened from the sidebar by
    # name (target url `...?room=<name>`), then joined from its panel; the panel's
    # "Join" is not a <button> and the last match is the panel's.
    join_call: str = 'text="Join"'
    # team tables (target url `...?table`): the first entry under this header is the
    # table people sit at, or "Hang out at a table" when nobody does
    tables_header: str = 'text="TEAM TABLES"'
    # a person in the sidebar's TEAM list (shows "Join" while they are in a conversation)
    team_member: str = 'div[draggable="true"]'
    start_table: str = 'text="Hang out at a table"'
    # in the call ("Leave Room" in a room, "Leave Conversation" in a 1:1, "Leave Tables")
    leave_call: str = (
        'button:has-text("Leave Room"), button:has-text("Leave Conversation"), '
        'button:has-text("Leave Tables")'
    )
    # in-call control whose label reads "Camera"; its button sits just below the label
    camera_label: str = 'div.btn-label:text-is("Camera")'
    # the same for the microphone (UNVERIFIED label text: confirm with the probe)
    mic_label: str = 'div.btn-label:text-matches("^(mic|microphone|mute|unmute|audio)$", "i")'
    participant_name: str = '[data-testid="participant-name"]'
    # pop-ups worth knowing about (incoming call, "X added you"…): logged by their
    # button labels so the real ones can be learned; never their free text
    notice: str = '[role="dialog"], [role="alertdialog"], [class*="toast" i], [class*="notif" i]'
    # clicked whenever it shows up, e.g. 'button:has-text("Accept")' to take calls.
    # Empty: off (set it once the real button is known from the logged notices).
    accept_call: str = ""
    # The speaking person's name in the call. Empty: found by Tandem's highlight (a
    # green outline/border/shadow on the speaker's tile), see SPEAKING_JS.
    speaking_participant: str = ""


class TandemDriver:
    platform = "tandem"
    capabilities = AdapterCapabilities(
        video_out=True, per_participant_audio=True, active_speaker=True
    )

    def __init__(
        self,
        selectors: TandemSelectors,
        username: SecretStr | None,
        password: SecretStr | None,
    ) -> None:
        self._sel = selectors
        self._user = username
        self._password = password

    @classmethod
    def from_settings(cls, settings: PlatformSettings | None, secrets: Secrets) -> TandemDriver:
        overrides = dict(settings.selectors) if settings is not None else {}
        known = {f.name for f in fields(TandemSelectors)}
        unknown = set(overrides) - known
        if unknown:
            raise ValueError(f"unknown tandem selectors: {sorted(unknown)}")
        user = pw = None
        if settings is not None and settings.username_secret and settings.password_secret:
            user = secrets.get(settings.username_secret)
            pw = secrets.get(settings.password_secret)
        return cls(TandemSelectors(**overrides), user, pw)

    async def join(self, page: Page, target: MeetingTarget) -> None:
        url, room = room_of(target.url)
        await page.goto(url, wait_until="domcontentloaded")
        await self._maybe_login(page)
        if not await page.locator(self._sel.signed_in).count():
            # Guest mode only when not signed in: signed-in pages have name/email
            # fields too (the "Invite teammates" box) that must never be typed into.
            await self._maybe_guest(page, target.display_name)
        if is_table(target.url):
            if not await self.in_meeting(page):
                await self._sit_at_table(page, table_person(target.url))
        else:
            if room and not await self.in_meeting(page):
                await self._open_room(page, room)
            if not await self.in_meeting(page):
                join = page.locator(self._sel.join_call).last
                if await join.count():
                    await join.click(force=True)
        try:
            await page.locator(self._sel.leave_call).first.wait_for(timeout=JOIN_TIMEOUT_MS)
        except PlaywrightTimeout as exc:
            raise TandemJoinError(
                "did not reach the call (selectors may need updating, see docs/platforms/tandem.md)"
            ) from exc
        await page.keyboard.press("Escape")  # a new table opens "Invite Participants" over it
        await self._camera_on(page)

    # -- joining by words (the navigator finds the way; see navigator.py) ---------------

    async def open_app(self, page: Page, target: MeetingTarget) -> None:
        """The app's start page, signed in, pop-ups closed: where the way in starts."""
        url, _ = room_of(target.url)
        parts = urlsplit(url)
        await page.goto(urlunsplit(parts._replace(query="")), wait_until="domcontentloaded")
        await self._maybe_login(page)
        await page.locator(self._sel.signed_in).first.wait_for(timeout=JOIN_TIMEOUT_MS)
        await page.wait_for_timeout(2000)  # the sidebar fills in after sign-in
        await page.keyboard.press("Escape")

    async def after_join(self, page: Page) -> None:
        """In the right call (checked): close pop-ups, show the avatar."""
        await page.keyboard.press("Escape")
        await self._camera_on(page)

    async def describe_call(self, page: Page) -> str:
        """The call on screen in words, for checking it's the one asked for."""
        header = await page.evaluate(CALL_HEADER_JS)
        people = await self.participants(page)
        names = ", ".join(people) or "(none read)"
        return f"Title bar: {header or '(none)'}\nPeople in the call: {names}"

    async def _camera_on(self, page: Page) -> None:
        """Tandem joins with the camera off: switch it on so the avatar is seen. Only
        when the avatar track isn't live already, so it is never toggled off."""
        live = "() => !!window.__cumulus?.cameraLive?.()"
        # A busy machine (many videos to decode) makes the avatar's track slow to
        # come live: check for a while before calling it a failure.
        for _ in range(5):
            await page.wait_for_timeout(2500)
            if await page.evaluate(live):
                return
            label = page.locator(self._sel.camera_label).first
            box = await label.bounding_box() if await label.count() else None
            if box is None:
                event(log, "camera control not found", logging.WARNING)
                return
            # the button is drawn below its label
            await page.mouse.click(box["x"] + box["width"] / 2, box["y"] + box["height"] + 30)
        await page.wait_for_timeout(1500)
        if not await page.evaluate(live):
            event(log, "camera did not turn on", logging.WARNING)

    @property
    def people_rows(self) -> str:
        """Rows in the sidebar's TEAM list: the navigator never clicks inside them (a
        "Join" there follows that person into whatever call they are in)."""
        return self._sel.team_member

    async def unmute(self, page: Page) -> bool:
        """Switch the in-call mic back on (someone in the call muted it). True once the
        voice track is live again; never clicks when it already is (no toggling off)."""
        live = "() => window.__cumulus?.micLive?.() ?? null"
        if await page.evaluate(live) is not False:
            return True
        label = page.locator(self._sel.mic_label).first
        box = await label.bounding_box() if await label.count() else None
        if box is None:
            event(log, "mic control not found", logging.WARNING)
            return False
        await page.mouse.click(box["x"] + box["width"] / 2, box["y"] + box["height"] + 30)
        for _ in range(10):
            await page.wait_for_timeout(200)
            if await page.evaluate(live) is not False:
                event(log, "mic back on")
                return True
        event(log, "mic did not come back on", logging.WARNING)
        return False

    async def _sit_at_table(self, page: Page, who: str = "") -> None:
        """Join the team's table, or start one when nobody is at one: either way, the
        first entry under the TEAM TABLES header. Never falls back to a room's Join."""
        await page.keyboard.press("Escape")  # pop-ups (invite teammates…) cover it
        header = page.locator(self._sel.tables_header).first
        try:
            await header.wait_for(timeout=JOIN_TIMEOUT_MS)
        except PlaywrightTimeout as exc:
            raise TandemJoinError("no TEAM TABLES section in the sidebar") from exc
        if who:
            # The TEAM list shows "Join" on a person who is in a conversation:
            # Tandem's own way into their table.
            person = page.locator(self._sel.team_member).filter(
                has=page.get_by_text(who, exact=True)
            )
            try:
                await person.first.wait_for(timeout=JOIN_TIMEOUT_MS)
            except PlaywrightTimeout as exc:
                raise TandemJoinError(f"no {who} in the team list") from exc
            # Bring them into view first (the list scrolls), and click without force,
            # so a click can never land on whatever else is under the pointer (a
            # room's Join).
            await person.first.scroll_into_view_if_needed(timeout=10_000)
            await person.first.hover()
            join = person.first.get_by_text("Join", exact=True)
            if not await join.count():
                raise TandemJoinError(f"{who} is not in a conversation to join")
            event(log, "joining a teammate's table", person=who)
            await join.first.click(timeout=10_000)
            return
        # header label -> its row -> the next block: the table card, or the start button
        block = header.locator("xpath=../following-sibling::*[1]")
        start = block.locator(self._sel.start_table)
        if await start.count():
            await start.first.click(force=True, timeout=10_000)
            return
        box = await block.bounding_box() if await block.count() else None
        if box is None:
            raise TandemJoinError("no team table to sit at")
        # The card's empty right side: an avatar on it starts a 1:1 with that person.
        await page.mouse.click(box["x"] + box["width"] - 12, box["y"] + box["height"] / 2)

    async def _open_room(self, page: Page, room: str) -> None:
        await page.keyboard.press("Escape")  # pop-ups (invite teammates…) cover the panel
        link = page.get_by_text(room, exact=True).first
        with contextlib.suppress(PlaywrightTimeout):
            await link.wait_for(timeout=8000)
        if not await link.count():
            # Rooms it isn't a member of hide under "N other active rooms" / "More rooms".
            more = page.get_by_text(re.compile(r"other active rooms?|more rooms", re.I)).first
            if await more.count():
                await more.click(force=True, timeout=10_000)
        try:
            await link.wait_for(timeout=JOIN_TIMEOUT_MS)
        except PlaywrightTimeout as exc:
            raise TandemJoinError(f"no room named {room!r} in the sidebar") from exc
        await link.click(force=True, timeout=10_000)  # overlays (invite box) cover it
        await page.locator(self._sel.join_call).last.wait_for(timeout=LOGIN_STEP_TIMEOUT_MS)

    async def _maybe_login(self, page: Page) -> None:
        # Signed-in pages have email fields too (the "Invite teammates" box), so the
        # sign-in marker decides, once the app has rendered one or the other.
        marker = page.locator(self._sel.signed_in).first
        with contextlib.suppress(PlaywrightTimeout):
            await marker.or_(page.locator(self._sel.login_password).first).wait_for(
                timeout=LOGIN_STEP_TIMEOUT_MS
            )
        if await marker.count():
            return
        email = page.locator(self._sel.login_email).first
        if not await email.count():
            return
        if self._user is None or self._password is None:
            raise TandemJoinError("Tandem asks for a login but no credentials are configured")
        event(log, "signing in to tandem")  # never log the values
        await email.fill(self._user.get_secret_value())
        password = page.locator(self._sel.login_password).first
        if not await password.count():
            # Two-step sign-in: the password field appears after the email is submitted.
            await page.locator(self._sel.login_submit).first.click()
            await password.wait_for(timeout=LOGIN_STEP_TIMEOUT_MS)
        await password.fill(self._password.get_secret_value())
        await page.locator(self._sel.login_submit).first.click()
        await page.wait_for_load_state("domcontentloaded")

    async def _maybe_guest(self, page: Page, display_name: str) -> None:
        name = page.locator(self._sel.guest_name).first
        if await name.count():
            await name.fill(display_name)
            await page.locator(self._sel.guest_join).first.click()

    async def leave(self, page: Page) -> None:
        button = page.locator(self._sel.leave_call).first
        if await button.count():
            await button.click()

    async def stream_names(self, page: Page) -> dict[str, str]:
        """Remote audio track id → the participant whose tile shows it.

        Off (2026-11-02): in a live Tandem call this put the wrong names on voices
        (Tandem's audio elements don't sit in the speaker's tile), and a wrong name
        is worse than "Someone". STREAM_NAMES_JS stays for when the layout is known.
        """
        return {}

    async def settle(self, page: Page) -> None:
        """Moved into another call (pulled into a conversation): camera back on."""
        await self._camera_on(page)

    async def notices(self, page: Page) -> list[str]:
        """Pop-ups showing now, each as its role/class and button labels."""
        if self._sel.accept_call:
            accept = page.locator(self._sel.accept_call).first
            if await accept.count() and await accept.is_visible():
                event(log, "accepting a call")
                await accept.click(force=True)
        labels = await page.locator(self._sel.notice).evaluate_all(
            """els => els.filter(e => e.offsetParent !== null).slice(0, 5).map(e => {
                 const kind = e.getAttribute("role") || "popup";
                 const buttons = [...e.querySelectorAll("button, [role=button]")]
                   .map(b => (b.innerText || b.getAttribute("aria-label") || "").trim())
                   .filter(t => t && t.length <= 24).slice(0, 4);
                 return `${kind}[${buttons.join("|")}]`;
               })"""
        )
        return [str(x)[:120] for x in labels]

    async def in_meeting(self, page: Page) -> bool:
        return await page.locator(self._sel.leave_call).count() > 0

    async def participants(self, page: Page) -> list[str]:
        names = await page.locator(self._sel.participant_name).all_inner_texts()
        return sorted({n.strip() for n in names if n.strip()})

    async def active_speakers(self, page: Page) -> list[str]:
        if self._sel.speaking_participant:
            names = await page.locator(self._sel.speaking_participant).all_inner_texts()
            return sorted({n.strip() for n in names if n.strip()})
        found = await page.evaluate(SPEAKING_JS, [self._sel.participant_name])
        return sorted({str(n) for n in found or []})

    async def tiles(self, page: Page) -> list[dict[str, object]]:
        """The call tiles' style chains (debugging the speaking highlight)."""
        return list(await page.evaluate(TILES_JS, [self._sel.participant_name]) or [])
