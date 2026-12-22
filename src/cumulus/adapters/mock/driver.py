"""Driver for `web/apps/mock-meeting`: the reference platform for contract tests.

Also the template for real platforms. Every selector lives here, nowhere else.
"""

from __future__ import annotations

from playwright.async_api import Page

from cumulus.adapters.base import AdapterCapabilities, MeetingTarget

JOIN_TIMEOUT_MS = 15_000


class MockMeetingDriver:
    platform = "mock"
    capabilities = AdapterCapabilities(
        video_out=True, per_participant_audio=True, active_speaker=True
    )

    async def join(self, page: Page, target: MeetingTarget) -> None:
        await page.goto(target.url, wait_until="domcontentloaded")
        await page.fill("#name", target.display_name)
        await page.click("#join")
        await page.wait_for_selector('body[data-view="room"]', timeout=JOIN_TIMEOUT_MS)

    async def leave(self, page: Page) -> None:
        if await self.in_meeting(page):
            await page.click("#leave")

    async def in_meeting(self, page: Page) -> bool:
        return await page.get_attribute("body", "data-view") == "room"

    async def participants(self, page: Page) -> list[str]:
        names = await page.eval_on_selector_all(
            "#participants li[data-participant]", "els => els.map(e => e.dataset.participant)"
        )
        return [str(n) for n in names]

    async def active_speakers(self, page: Page) -> list[str]:
        names = await page.eval_on_selector_all(
            "#participants li.speaking", "els => els.map(e => e.dataset.participant)"
        )
        return [str(n) for n in names]
