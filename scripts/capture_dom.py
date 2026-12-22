"""Capture candidate selectors from a meeting web app, to write a platform driver.

Opens a VISIBLE browser at the given URL. A human signs in and moves through
the app; at each step press Enter in this terminal to snapshot the interactive
elements (buttons, inputs, labelled elements, test ids) into a JSON file.
Nothing is sent anywhere, and no credentials are stored by this script.

    uv run python scripts/capture_dom.py https://app.tandem.chat/... [--chrome /usr/bin/google-chrome]
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from playwright.async_api import async_playwright

SNAPSHOT_JS = """
() => {
  const pick = el => ({
    tag: el.tagName.toLowerCase(),
    text: (el.innerText || el.value || '').trim().slice(0, 80),
    aria: el.getAttribute('aria-label'),
    role: el.getAttribute('role'),
    testid: el.getAttribute('data-testid') || el.getAttribute('data-test-id') || el.getAttribute('data-qa'),
    id: el.id || null,
    name: el.getAttribute('name'),
    type: el.getAttribute('type'),
    placeholder: el.getAttribute('placeholder'),
    classes: (el.className && typeof el.className === 'string') ? el.className.split(/\\s+/).slice(0, 6) : [],
    data: Object.fromEntries([...el.attributes].filter(a => a.name.startsWith('data-')).slice(0, 8).map(a => [a.name, a.value.slice(0, 60)])),
  });
  const sel = 'button, input, [role=button], [aria-label], [data-testid], [data-test-id], video, audio';
  return [...document.querySelectorAll(sel)].slice(0, 800).map(pick);
}
"""

STEPS = ("signin", "room", "in-call", "someone-speaking")
# The bot's own browser profile: signing in here signs the bot in, and the
# folder can be copied to a server that has no screen (docs/platforms/tandem.md).
BOT_PROFILE = Path("~/.local/state/cumulus/profiles/tandem").expanduser()


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("--chrome", default="/usr/bin/google-chrome")
    ap.add_argument("--out", type=Path, default=Path())
    ap.add_argument("--prefix", default="tandem-dom")
    ap.add_argument("--profile", type=Path, default=BOT_PROFILE)
    args = ap.parse_args()
    await asyncio.to_thread(args.profile.mkdir, parents=True, exist_ok=True, mode=0o700)
    async with async_playwright() as pw:
        browser = await pw.chromium.launch_persistent_context(
            str(args.profile), executable_path=args.chrome, headless=False
        )
        page = browser.pages[0] if browser.pages else await browser.new_page()
        await page.goto(args.url)
        for step in STEPS:
            await asyncio.to_thread(input, f"Get to the '{step}' screen, then press Enter… ")
            elements = await page.evaluate(SNAPSHOT_JS)
            path = args.out / f"{args.prefix}-{step}.json"
            path.write_text(json.dumps({"url": page.url, "elements": elements}, indent=2))
            print(f"  wrote {path} ({len(elements)} elements)")
        await browser.close()


if __name__ == "__main__":
    asyncio.run(main())
