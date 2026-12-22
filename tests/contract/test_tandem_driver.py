"""The Tandem driver against stand-in pages (real Chrome): sign-in and joining a room.

Stand-ins mirror what was captured from the real app on 2026-11-01; this checks the
flow itself: one-page and two-step (email, then password) sign-in forms.
"""

from __future__ import annotations

import shutil

import pytest
from playwright.async_api import async_playwright

from cumulus.adapters.tandem.driver import TandemDriver
from cumulus.config.secrets import Secrets
from cumulus.config.settings import PlatformSettings

CHROME = shutil.which("google-chrome") or shutil.which("chromium")
pytestmark = [
    pytest.mark.browser,
    pytest.mark.skipif(CHROME is None, reason="system Chrome not found"),
]

ONE_PAGE = """
<form onsubmit="event.preventDefault(); const q = (s) => document.querySelector(s).value;
  document.body.dataset.done = q('[type=email]') + '|' + q('[type=password]')">
  <input type="email"><input type="password"><button type="submit">Sign in</button>
</form>"""

TWO_STEP = """
<form onsubmit="event.preventDefault();
  const pw = document.querySelector('[type=password]');
  if (!pw) { setTimeout(() => { const p = document.createElement('input'); p.type = 'password';
    this.insertBefore(p, this.querySelector('button')); }, 300); return; }
  document.body.dataset.done = document.querySelector('[type=email]').value + '|' + pw.value">
  <input type="email"><button type="submit">Continue</button>
</form>"""


@pytest.mark.parametrize("html", [ONE_PAGE, TWO_STEP], ids=["one-page", "two-step"])
async def test_sign_in_fills_email_then_password(html: str) -> None:
    driver = TandemDriver.from_settings(
        PlatformSettings(username_secret="U", password_secret="P"),
        Secrets({}, {"U": "sky@example.com", "P": "pw-123"}),
    )
    async with async_playwright() as pw:
        browser = await pw.chromium.launch(executable_path=CHROME, headless=True)
        page = await browser.new_page()
        await page.set_content(html)
        await driver._maybe_login(page)
        await page.wait_for_function("document.body.dataset.done !== undefined", timeout=5000)
        assert await page.evaluate("document.body.dataset.done") == "sky@example.com|pw-123"
        await browser.close()


ROOMS_PAGE = """
<input placeholder="Search"><input type="email" placeholder="name@example.com">
<div id="overlay" style="position:fixed;inset:0;background:#0003">Invite Teammates</div>
<nav><div>Marketing</div><div class="room">Design review</div><span>Join</span></nav>
<main></main>
<script>
document.addEventListener('keydown', e => { if (e.key === 'Escape') overlay.remove(); });
document.querySelector('.room').onclick = () => {
  document.querySelector('main').innerHTML = '<div class="panel"><div id="j">Join</div></div>';
  j.onclick = () => document.querySelector('main').innerHTML = '<button>Leave Room</button>';
};
</script>"""


TABLE_PAGE = """<!doctype html>
<input placeholder="Search">
<div><div><div>TEAM TABLES</div><div>[?]</div><div>add</div></div>
<div style="width:280px">%s</div></div>
<div><div><div>ROOMS</div></div><div><div class="room">Marketing</div><div>Join</div></div></div>
<main></main>
<script>
const sit = () => document.querySelector('main').innerHTML =
  '<button>Leave Tables</button><div id="invite" role="dialog">Invite Participants</div>';
document.querySelector('.entry').onclick = e => e.target.closest('.av')
  ? document.querySelector('main').innerHTML = '<div>a new 1:1</div>' : sit();
document.addEventListener('keydown', e => { if (e.key === 'Escape') invite?.remove(); });
</script>"""


@pytest.mark.parametrize(
    "entry",
    [
        # people at a table: join it, never by an avatar (that starts a 1:1)
        '<div class="entry" style="width:280px;height:58px">'
        '<span class="av">A</span><span class="av">P</span></div>',
        '<div class="entry"><span>+</span> Hang out at a table</div>',  # nobody: start one
    ],
)
async def test_sits_at_the_team_table(entry: str) -> None:
    from cumulus.adapters.base import MeetingTarget
    from cumulus.adapters.tandem.driver import is_table

    assert is_table("https://tandem.chat/app/web?table")
    assert not is_table("https://tandem.chat/app/web?room=Table")
    driver = TandemDriver.from_settings(PlatformSettings(), Secrets({}, {}))
    async with async_playwright() as pw:
        browser = await pw.chromium.launch(executable_path=CHROME, headless=True)
        page = await browser.new_page()
        await page.route(
            "https://tandem.chat/**",
            lambda route: route.fulfill(content_type="text/html", body=TABLE_PAGE % entry),
        )
        await driver.join(
            page, MeetingTarget("tandem", "https://tandem.chat/app/web?table", "Nova")
        )
        assert await driver.in_meeting(page)
        assert await page.locator("#invite").count() == 0  # the invite pop-up is closed
        await browser.close()


async def test_joins_a_room_by_name_from_the_sidebar() -> None:
    from cumulus.adapters.base import MeetingTarget
    from cumulus.adapters.tandem.driver import room_of

    assert room_of("https://tandem.chat/app/web?room=Design%20review") == (
        "https://tandem.chat/app/web",
        "Design review",
    )
    assert room_of("https://tandem.chat/j/abc") == ("https://tandem.chat/j/abc", None)
    driver = TandemDriver.from_settings(PlatformSettings(), Secrets({}, {}))
    async with async_playwright() as pw:
        browser = await pw.chromium.launch(executable_path=CHROME, headless=True)
        page = await browser.new_page()
        await page.route(
            "https://tandem.chat/**",
            lambda route: route.fulfill(content_type="text/html", body=ROOMS_PAGE),
        )
        target = MeetingTarget("tandem", "https://tandem.chat/app/web?room=Design review", "Nova")
        await driver.join(page, target)
        assert await driver.in_meeting(page)
        # signed in: neither the login nor the guest step touched the invite box
        assert await page.evaluate("document.querySelector('[type=email]')?.value ?? ''") == ""
        await browser.close()


SPEAKING_PAGE = """<!doctype html>
<div class="tile" style="box-shadow: rgb(46, 204, 113) 0px 0px 0px 3px"><div>
  <span data-testid="participant-name">Ana</span></div></div>
<div class="tile" style="box-shadow: rgba(0, 0, 0, 0.2) 0px 1px 2px"><div>
  <span data-testid="participant-name">Bob</span></div></div>"""


async def test_the_green_highlight_marks_who_is_speaking() -> None:
    driver = TandemDriver.from_settings(PlatformSettings(), Secrets({}, {}))
    async with async_playwright() as pw:
        browser = await pw.chromium.launch(executable_path=CHROME, headless=True)
        page = await browser.new_page()
        await page.set_content(SPEAKING_PAGE)
        assert await driver.active_speakers(page) == ["Ana"]
        tiles = await driver.tiles(page)
        assert [t["name"] for t in tiles] == ["Ana", "Bob"]
        await browser.close()
