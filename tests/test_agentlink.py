from __future__ import annotations

import json

import httpx
import pytest
from pydantic import SecretStr

from cumulus.agentlink import link as sl
from cumulus.agentlink.link import (
    DelegationError,
    DelegationRequest,
    DelegationResult,
    HttpAgentLink,
)

REQ = DelegationRequest("Open a ticket", "Ana", "Daily scrum", "tandem", "s1")


def make(handler: httpx.MockTransport) -> tuple[HttpAgentLink, httpx.AsyncClient]:
    http = httpx.AsyncClient(transport=handler)
    return HttpAgentLink(
        http, "https://agent.test/", SecretStr("tok"), "https://me.test/v1/delegations"
    ), http


async def test_delegate_sends_an_unverified_public_request_with_a_callback() -> None:
    seen: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return httpx.Response(202, json={"status": "accepted"})

    link, http = make(httpx.MockTransport(handler))
    async with http:
        ticket = await link.delegate(REQ)
    body = json.loads(seen[0].content)
    assert seen[0].url == "https://agent.test/api/meeting/delegate"
    assert seen[0].headers["authorization"] == "Bearer tok"
    assert body["requested_by"] == {"display_name": "Ana", "verified": False}
    assert body["context"]["scope"] == "public"
    assert body["context"]["session"] == "s1"
    assert body["callback_url"] == f"https://me.test/v1/delegations/{ticket}/result"
    assert link.deliver(DelegationResult(ticket, True, "done"))
    assert not link.deliver(DelegationResult(ticket, True, "again")), "once per ticket"
    assert not link.deliver(DelegationResult("forged", True, "x"))


async def test_delegate_refused_raises() -> None:
    link, http = make(httpx.MockTransport(lambda r: httpx.Response(429)))
    async with http:
        with pytest.raises(DelegationError):
            await link.delegate(REQ)


async def test_briefing_is_cached_and_survives_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = {"n": 0, "fail": False}

    def handler(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        assert req.url.path == "/api/meeting/briefing"
        if calls["fail"]:
            return httpx.Response(503)
        return httpx.Response(
            200, json={"name": "Nova", "identity": "You are Nova.", "memory": "m"}
        )

    link, http = make(httpx.MockTransport(handler))
    async with http:
        first = await link.briefing()
        assert first is not None
        assert (first.name, first.identity, first.memory) == ("Nova", "You are Nova.", "m")
        assert await link.briefing() is first
        assert calls["n"] == 1, "cached within the TTL"
        monkeypatch.setattr(sl, "BRIEFING_TTL_S", 0.0)
        calls["fail"] = True
        assert await link.briefing() is first, "a failed refresh keeps the last good one"


async def test_briefing_without_identity_is_none() -> None:
    link, http = make(httpx.MockTransport(lambda r: httpx.Response(200, json={"memory": "x"})))
    async with http:
        assert await link.briefing() is None


async def test_post_notes_sends_the_transcript_and_tracks_the_ticket() -> None:
    seen: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return httpx.Response(202, json={"status": "accepted"})

    link, http = make(httpx.MockTransport(handler))
    lines = [{"at": "2026-11-01T10:00:00+00:00", "speaker": "Ana", "text": "hi", "self": False}]
    async with http:
        ticket = await link.post_notes("standup", "both", "Daily scrum", lines, ["Bob"])
    body = json.loads(seen[0].content)
    assert body["participants"] == ["Bob"]
    assert seen[0].url == "https://agent.test/api/meeting/notes"
    assert (body["channel"], body["kind"], body["transcript"]) == ("standup", "both", lines)
    assert body["callback_url"].endswith(f"/{ticket}/result")
    assert link.deliver(DelegationResult(ticket, True, "Posted"))


async def test_briefing_reads_notes_channels() -> None:
    body = {"identity": "You are Nova.", "notes_channels": ["standup", 3, ""]}
    link, http = make(httpx.MockTransport(lambda r: httpx.Response(200, json=body)))
    async with http:
        brief = await link.briefing()
    assert brief is not None
    assert brief.notes_channels == ("standup",)
