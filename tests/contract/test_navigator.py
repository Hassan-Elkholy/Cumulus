"""Joining a meeting described in words, on a mock meeting app, in real Chromium."""

from __future__ import annotations

import json
import shutil
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("playwright")
from playwright.async_api import async_playwright

from cumulus.adapters.base import MeetingTarget
from cumulus.adapters.browser.navigator import (
    NavigationError,
    Navigator,
    SkillStore,
    goal_of,
    vague_goal,
    with_goal,
)
from cumulus.adapters.tandem.driver import TandemDriver
from cumulus.brain.llm import ChatRequest, StreamDone, StreamEvent
from cumulus.brain.toolstream import ToolCompleted
from cumulus.config.secrets import Secrets
from cumulus.config.settings import PlatformSettings

CHROME = shutil.which("google-chrome") or shutil.which("chromium")
pytestmark = [
    pytest.mark.browser,
    pytest.mark.skipif(CHROME is None, reason="system Chrome not found"),
]

APP = """<!doctype html>
<style>.join { cursor: pointer }</style>
<input placeholder="Search">
<div class="person"><div>Bob</div><div class="join">Join</div></div>
<div class="person"><div>Ana</div><div class="join">Join</div></div>
<div class="person"><div>Ana</div><div class="join">Invite</div></div>
<main></main>
<script>
document.querySelectorAll('.person').forEach((p) => p.querySelector('.join').onclick = () => {
  const who = p.firstElementChild.textContent;
  document.querySelector('main').innerHTML =
    `<button>Leave Tables</button><span data-testid="participant-name">${who}</span>`;
});
</script>"""


class FakeModel:
    """Reads the snapshot like a model would: clicks the Join next to `person`;
    says yes when the call shows `expect`."""

    def __init__(self, person: str, expect: str, button: str = "Join") -> None:
        self.person = person
        self.button = button
        self.expect = expect
        self.nav_calls = 0

    async def stream(
        self, request: ChatRequest, _fields: dict[str, tuple[str, ...]]
    ) -> AsyncIterator[StreamEvent]:
        names = {t["function"]["name"] for t in request.tools}
        content = request.messages[-1]["content"]
        text = content if isinstance(content, str) else content[0]["text"]
        if "verdict" in names:
            answer = "yes" if f"People in the call: {self.expect}" in text else "no"
            yield _call("verdict", {"answer": answer})
        else:
            self.nav_calls += 1
            for line in text.splitlines():
                if f'"{self.button}"' in line and f'in: "{self.person}' in line:
                    yield _call("click", {"ref": line.split("]")[0].strip("[")})
                    break
            else:
                yield _call("give_up", {"reason": "no such person"})
        yield StreamDone("tool_calls", None, None, None)


def _call(name: str, args: dict[str, Any]) -> ToolCompleted:
    return ToolCompleted(0, name, "c0", args, json.dumps(args))


async def _join(
    model: FakeModel, skills: SkillStore, goal: str, people: str = ""
) -> tuple[bool, str]:
    sel = {"team_member": people} if people else {}
    driver = TandemDriver.from_settings(PlatformSettings(selectors=sel), Secrets({}, {}))
    nav = Navigator(model, "m", skills, screenshots=False)
    target = MeetingTarget("tandem", with_goal("https://tandem.chat/app/web", goal), "Nova")
    async with async_playwright() as pw:
        browser = await pw.chromium.launch(executable_path=CHROME, headless=True)
        page = await browser.new_page()
        await page.route(
            "https://tandem.chat/**",
            lambda route: route.fulfill(content_type="text/html", body=APP),
        )

        async def reopen() -> None:
            await driver.open_app(page, target)

        await reopen()
        try:
            await nav.reach(page, driver, "tandem", goal_of(target.url), reopen)
            return True, await driver.describe_call(page)
        finally:
            await browser.close()


async def test_finds_the_way_checks_it_and_keeps_it_as_a_skill(tmp_path: Path) -> None:
    skills = SkillStore(tmp_path)
    model = FakeModel("Ana", "Ana")
    ok, call = await _join(model, skills, "Ana's table")
    assert ok
    assert "Ana" in call
    assert model.nav_calls == 1
    (step,) = skills.get("tandem", "ana's  TABLE") or []
    assert (step.action, step.text, step.ctx) == ("click", "Join", "Ana Join")

    again = FakeModel("nobody", "Ana")  # would give up if asked: the skill must do it
    ok, _ = await _join(again, skills, "Ana's table")
    assert ok
    assert again.nav_calls == 0


async def test_the_wrong_call_is_left_and_reported(tmp_path: Path) -> None:
    model = FakeModel("Bob", "Ana")  # walks into Bob's call; the check says no
    with pytest.raises(NavigationError, match="not the one asked for"):
        await _join(model, SkillStore(tmp_path), "Ana's table")
    assert SkillStore(tmp_path).get("tandem", "Ana's table") is None


async def test_a_skill_that_lands_wrong_is_relearned(tmp_path: Path) -> None:
    skills = SkillStore(tmp_path)
    await _join(FakeModel("Bob", "Bob"), skills, "Ana's table")  # a bad skill gets saved
    model = FakeModel("Ana", "Ana")
    ok, call = await _join(model, skills, "Ana's table")
    assert ok
    assert "Ana" in call
    assert model.nav_calls == 1  # the skill landed in Bob's call: found the way again
    (step,) = skills.get("tandem", "Ana's table") or []
    assert step.ctx == "Ana Join"


async def test_forbidden_buttons_are_never_clicked(tmp_path: Path) -> None:
    with pytest.raises(NavigationError):
        await _join(FakeModel("Ana", "Ana", button="Invite"), SkillStore(tmp_path), "Ana's table")


def test_goal_urls() -> None:
    url = with_goal("https://tandem.chat/app/web?room=Old", "Ana's table")
    assert goal_of(url) == "Ana's table"
    assert "room=" not in url


async def test_never_follows_a_person_from_the_people_list(tmp_path: Path) -> None:
    # 2026-11-05: a "Join" next to a person took it into someone else's private call.
    model = FakeModel("Ana", "Ana")
    with pytest.raises(NavigationError):
        await _join(model, SkillStore(tmp_path), "Ana's table", people=".person")


async def test_a_goal_that_points_instead_of_naming_is_refused(tmp_path: Path) -> None:
    model = FakeModel("Ana", "Ana")
    with pytest.raises(NavigationError, match="by its name"):
        await _join(model, SkillStore(tmp_path), "the current conversation")
    assert model.nav_calls == 0


def test_vague_goals() -> None:
    for goal in ("the current conversation", "where I am", "join me", "this call", ""):
        assert vague_goal(goal), goal
    for goal in ("Ops development office", "Ana's table", "the design review call"):
        assert not vague_goal(goal), goal
