"""cumulus ↔ a main agent over real HTTP: briefing,
delegate → callback → reported result, and meeting notes → posted. Brain and
meeting are scripted; everything between is real."""

import asyncio
import json
import sys

import httpx
import numpy as np
import uvicorn
from pydantic import SecretStr

from cumulus.adapters.base import AudioFrames, ParticipantsChanged
from cumulus.agentlink.link import HttpAgentLink
from cumulus.audio.vad import RATE, EnergyVad
from cumulus.config.settings import BrainSettings, Persona, PlatformSettings, PresencePolicy
from cumulus.control.api import create_app
from cumulus.control.scheduler import Scheduler
from cumulus.core.clock import SystemClock
from cumulus.gate.policy import Gate
from cumulus.protocol.catalog import load_catalog
from cumulus.session.manager import ManagerConfig, SessionManager
from cumulus.session.session import SessionServices
from cumulus.testing.fakes import FakeAdapter, ScriptedChat, ScriptedTranscriber, tool_call

PERSONA = Persona(name="Nova", personality="FALLBACK PERSONA")


def frames():
    t = np.arange(int(1.0 * RATE)) / RATE
    tone = (0.3 * np.sin(2 * np.pi * 180 * t) * 32767).astype("<i2").tobytes()
    data = bytes(int(0.3 * RATE) * 2) + tone + bytes(RATE * 2)
    step = RATE * 2 // 10
    return [
        AudioFrames(stream_id="s1", seq=i, pcm=data[o : o + step])
        for i, o in enumerate(range(0, len(data), step))
    ]


async def until(pred, within, what):
    async with asyncio.timeout(within):
        while not pred():
            await asyncio.sleep(0.05)
    print("ok:", what)


async def main():
    http = httpx.AsyncClient()
    link = HttpAgentLink(
        http, "http://127.0.0.1:5099", SecretStr("e2e-in"), "http://127.0.0.1:8766/v1/delegations"
    )
    chat = ScriptedChat(
        [
            [
                *tool_call("speak", json.dumps({"text": "Let me check."}), 0),
                *tool_call(
                    "delegate", json.dumps({"task": "Find why login times out (asked by Ana)"}), 1
                ),
            ],
            tool_call("speak", json.dumps({"text": "Found it: the session TTL is 30 seconds."})),
        ]
    )
    adapters = []

    def factory(platform):
        adapters.append(FakeAdapter())
        return adapters[-1]

    services = lambda: SessionServices(
        clock=SystemClock(),
        persona=PERSONA,
        catalog=load_catalog(),
        transcriber=ScriptedTranscriber(
            ["Nova, why does login keep timing out? The Asian says so."]
        ),
        synthesizer=__import__("cumulus.voice.tts", fromlist=["ToneSynthesizer"]).ToneSynthesizer(
            16000
        ),
        chat=chat,
        gate=Gate(PERSONA.all_names(), None),
        vad_factory=EnergyVad,
        agent=link,
    )
    mgr = SessionManager(
        ManagerConfig(
            platforms={
                "tandem": PlatformSettings(allowed_hosts=("tandem.chat",), greet_on_join=False)
            },
            presence=PresencePolicy(),
            brain=BrainSettings(endpoint="x", model="m", listen=False),
            max_sessions=1,
            display_name="Nova",
            default_eagerness=0,
        ),
        factory,
        services,
    )
    sched = Scheduler(
        SystemClock(),
        (),
        __import__("pathlib").Path(sys.argv[1]) / "s.json",
        lambda e: asyncio.sleep(0),
    )
    app = create_app(mgr, sched, link, SecretStr("ctl"), SecretStr("e2e-cb"), ("127.0.0.1:8766",))
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=8766, log_level="warning"))
    srv = asyncio.create_task(server.serve())
    await asyncio.sleep(1)

    session = await mgr.start("tandem", "https://tandem.chat/r/daily", "resident")
    await until(lambda: adapters and adapters[0].target is not None, 5, "joined")
    adapters[0].push(ParticipantsChanged(("Ana", "Bob")), *frames())
    await until(lambda: len(chat.requests) >= 1, 10, "addressed turn ran")
    system = chat.requests[0].messages[0]["content"]
    brief = await link.briefing()
    assert brief is not None and system.startswith(brief.identity.strip()[:60]), system[:80]
    assert "FALLBACK PERSONA" not in system and "login-timeout" in system
    print("ok: system prompt is the main agent's identity + team memory")
    tools = {t["function"]["name"] for t in chat.requests[0].tools}
    assert "post_meeting_notes" in tools, tools
    await until(
        lambda: len(chat.requests) >= 2,
        15,
        "the agent called back and the result was reported in a pause",
    )
    report = chat.requests[1].messages[-1]["content"]
    assert "session TTL is 30 s" in report, report[-400:]
    print("ok: result text reached the brain:", report.split("Reported outcome")[1][:120])
    await until(lambda: any(len(c.pcm) for c in adapters[0].played), 5, "audio played")

    ticket = await session.post_notes("standup", "both")
    async with httpx.AsyncClient() as c:

        async def posted():
            return (await c.get("http://127.0.0.1:5099/__posted")).json()

        for _ in range(100):
            items = await posted()
            if len(items) >= 2:
                break
            await asyncio.sleep(0.1)
    kinds = sorted(i[0] for i in items)
    assert kinds == ["post", "upload"], items
    post = next(i for i in items if i[0] == "post")
    up = next(i for i in items if i[0] == "upload")
    assert "@all" not in post[2], post
    assert "The agent says so" in up[2] and "Asian" not in up[2], up[2][:300]
    print("ok: notes posted to", post[1], "| mention defused | transcript cleaned (Asian -> agent)")
    await until(lambda: ticket not in session._tickets, 5, "notes ticket reported back")
    await mgr.leave(session.id)
    await mgr.wait_idle()
    server.should_exit = True
    await srv
    await http.aclose()
    print("E2E PASSED")


asyncio.run(main())
