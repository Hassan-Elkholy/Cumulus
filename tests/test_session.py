"""Session behavior end to end with fakes: real hearing, gate, brain plumbing,
voice queue and avatar controller; scripted meeting, ASR and LLM."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Callable
from pathlib import Path

import numpy as np
import pytest

from cumulus.adapters.base import AudioFrames, Left, MeetingTarget, ParticipantsChanged, Playback
from cumulus.agentlink.link import (
    AgentLink,
    Briefing,
    DelegationError,
    DelegationResult,
    NullAgentLink,
)
from cumulus.audio.vad import RATE, EnergyVad
from cumulus.config.settings import BrainSettings, InterruptionSettings, Persona, PresencePolicy
from cumulus.core.clock import SystemClock
from cumulus.gate.decider import Answer, Decider, Question
from cumulus.gate.policy import Gate
from cumulus.hearing.voices import VoiceBook
from cumulus.protocol.catalog import load_catalog
from cumulus.session.session import Session, SessionConfig, SessionServices, State
from cumulus.session.transcript import Line
from cumulus.testing.fakes import (
    FakeAdapter,
    RecordingAgentLink,
    ScriptedChat,
    ScriptedTranscriber,
    tool_call,
)
from cumulus.voice.tts import ToneSynthesizer

PERSONA = Persona(name="Nova", wake_words=("novah",), personality="Shy cloud.")
TARGET = MeetingTarget(platform="fake", url="fake://standup", display_name="Nova")


def speech(seconds: float, amp: float) -> bytes:
    t = np.arange(int(seconds * RATE)) / RATE
    return (amp * np.sin(2 * np.pi * 180 * t) * 32767).astype("<i2").tobytes()


def utterance_frames(stream: str = "s1", seconds: float = 1.0) -> list[AudioFrames]:
    data = speech(0.3, 0) + speech(seconds, 0.3) + speech(1.0, 0)
    step = RATE * 2 // 10
    return [
        AudioFrames(stream_id=stream, seq=i, pcm=data[o : o + step])
        for i, o in enumerate(range(0, len(data), step))
    ]


def make(
    *,
    texts: list[str] | None = None,
    chat: ScriptedChat | None = None,
    agent: AgentLink | None = None,
    presence: PresencePolicy | None = None,
    mode: str = "meeting",
    greet: bool = False,
    eagerness: float = 0,
    interruptions: InterruptionSettings | None = None,
    brain: BrainSettings | None = None,
    decider: Decider | None = None,
    voices: VoiceBook | None = None,
) -> tuple[Session, FakeAdapter, ScriptedChat]:
    adapter = FakeAdapter()
    chat = chat or ScriptedChat()
    services = SessionServices(
        clock=SystemClock(),
        persona=PERSONA,
        catalog=load_catalog(),
        transcriber=ScriptedTranscriber(texts or []),
        synthesizer=ToneSynthesizer(16_000),
        chat=chat,
        gate=Gate(PERSONA.all_names(), decider),
        vad_factory=EnergyVad,
        agent=agent or NullAgentLink(),
        voices=voices,
    )
    config = SessionConfig(
        target=TARGET,
        mode=mode,  # type: ignore[arg-type]
        eagerness=eagerness,
        presence=presence or PresencePolicy(join_grace_s=60, empty_grace_s=60),
        brain=brain or BrainSettings(endpoint="x", model="m"),
        interruptions=interruptions or InterruptionSettings(),
        greet_on_join=greet,
    )
    return Session("sess1", adapter, config, services), adapter, chat


async def until(pred: Callable[[], bool], within: float = 5.0) -> None:
    """Poll a condition: the session is observed from outside, not instrumented."""
    async with asyncio.timeout(within):
        while not pred():  # noqa: ASYNC110 - deliberate polling in a test helper
            await asyncio.sleep(0.02)


def say(text: str, emotion: str = "happy") -> list[dict[str, object]]:
    return tool_call("speak", json.dumps({"emotion": emotion, "text": text}))


async def test_greets_on_join_with_a_happy_face() -> None:
    session, adapter, chat = make(chat=ScriptedChat([say("Hi everyone!")]), greet=True)
    run = asyncio.create_task(session.run())
    await until(lambda: len(adapter.played) > 0)
    assert session.state is State.LIVE
    assert any(s.emotion == "happy" for s in adapter.avatars)
    assert any(s.trick == "bounce" for s in adapter.avatars)
    assert "greet" in chat.requests[0].messages[-1]["content"]
    await session.leave()
    assert await run == "requested"
    assert adapter.left


async def test_answers_when_named_and_records_its_own_line() -> None:
    chat = ScriptedChat([say("Yes, I can hear you!")])
    session, adapter, _ = make(texts=["Nova, can you hear us?"], chat=chat)
    run = asyncio.create_task(session.run())
    adapter.push(ParticipantsChanged(("Ana",)), *utterance_frames())
    await until(lambda: len(adapter.played) > 0)
    assert session.status()["replies"] == 1
    assert session.status()["recent_decisions"][-1]["rule"] == "name"
    rendered = chat.requests[0].messages[-1]["content"]
    assert "Nova, can you hear us?" in rendered
    assert "you were addressed by name" in rendered
    await session.leave()
    await run


async def test_cues_in_speech_play_in_order_and_are_never_spoken() -> None:
    text = "{twirl} Great news! We shipped. {sparkle}"
    call = tool_call("speak", json.dumps({"emotion": "excited", "text": text}))
    session, adapter, _ = make(texts=["Nova, we shipped it!"], chat=ScriptedChat([call]))
    run = asyncio.create_task(session.run())
    adapter.push(*utterance_frames())
    await until(lambda: any(s.trick == "sparkle" for s in adapter.avatars), within=10)
    tricks = [s.trick for s in adapter.avatars if s.trick]
    assert tricks.index("twirl") < tricks.index("sparkle")
    assert any(s.emotion == "excited" for s in adapter.avatars)
    assert session.status()["replies"] == 1
    await session.leave()
    await run


async def test_listening_turn_can_delegate_quietly_but_never_speak(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import cumulus.session.session as session_mod

    monkeypatch.setattr(session_mod, "LISTEN_QUIET_S", 0.2)
    link = RecordingAgentLink()
    # The model tries to talk anyway, then delegates.
    turn = [
        *tool_call("speak", json.dumps({"text": "I can check that!"}), 0),
        *tool_call("delegate", json.dumps({"task": "Find why login times out"}), 1),
    ]
    chat = ScriptedChat([turn])
    session, adapter, _ = make(texts=["Ana, any idea why login times out?"], chat=chat, agent=link)
    run = asyncio.create_task(session.run())
    adapter.push(ParticipantsChanged(("Ana", "Bob")), *utterance_frames())
    await until(lambda: len(link.requests) == 1, within=8)
    req = chat.requests[0]
    names = {t["function"]["name"] for t in req.tools}
    assert "speak" not in names
    assert {"delegate", "express", "stay_silent"} <= names
    assert req.priority is None, "background turns never jump the shared queue"
    await until(lambda: bool(session.status()["tasks"]))
    assert session.status()["tasks"] == [
        {"task": "Find why login times out", "state": "working", "asked": False}
    ]
    await asyncio.sleep(0.3)
    assert adapter.played == []
    assert session.status()["replies"] == 0
    # The result comes back: in a group, unasked work is never announced; it is
    # remembered in case someone asks.
    assert session.on_delegation_result(DelegationResult("t1", True, "Session TTL is 30 s"))
    await asyncio.sleep(1.0)
    assert len(chat.requests) == 1
    assert session.status()["tasks"][0]["state"] == "done"
    await session.leave()
    await run


async def test_can_leave_while_still_joining() -> None:
    session, adapter, _ = make()
    adapter.join_delay_s = 60  # nobody ever lets it in
    run = asyncio.create_task(session.run())
    await asyncio.sleep(0.1)
    await session.leave("interrupted")
    assert await asyncio.wait_for(run, 3) == "interrupted"
    assert adapter.left


async def test_background_work_is_capped() -> None:
    link = RecordingAgentLink()
    again = tool_call("delegate", json.dumps({"task": "Look into the login timeout"}))
    chat = ScriptedChat([again, again])
    session, adapter, _ = make(chat=chat, agent=link)
    run = asyncio.create_task(session.run())
    await until(lambda: adapter.target is not None)
    await session._listen_turn()
    await until(lambda: len(link.requests) == 1)
    await session._listen_turn()  # same topic in new words, seconds later
    await asyncio.sleep(0.1)
    assert len(link.requests) == 1
    assert "delegate" not in {t["function"]["name"] for t in chat.requests[1].tools}
    await session.leave()
    await run


async def test_stays_quiet_when_not_addressed() -> None:
    chat = ScriptedChat()
    session, adapter, _ = make(texts=["Ana, did the release go out?"], chat=chat, eagerness=0)
    run = asyncio.create_task(session.run())
    adapter.push(*utterance_frames())
    await until(lambda: session.status()["utterances_heard"] == 1)
    await asyncio.sleep(0.2)
    assert chat.requests == []
    assert adapter.played == []
    await session.leave()
    await run


async def test_text_outside_tools_is_never_spoken() -> None:
    chat = ScriptedChat([tool_call("stay_silent", "{}")], content=["I think I should say hi"])
    session, adapter, _ = make(texts=["Nova?"], chat=chat)
    run = asyncio.create_task(session.run())
    adapter.push(*utterance_frames())
    await until(lambda: len(chat.requests) == 1)
    await asyncio.sleep(0.3)
    # Named, so it must answer: with the fallback line, never the stray text.
    said = [ln["text"] for ln in session.transcript()["lines"] if ln["self"]]
    assert said == ["Sorry, I lost that for a second. Could you say it again?"]
    await session.leave()
    await run


async def talked_over(
    text: str, people: tuple[str, ...] = (), **kw: object
) -> tuple[Session, FakeAdapter, ScriptedChat]:
    """The persona is speaking and someone talks over it, saying `text`."""
    quick = InterruptionSettings(resume_after_s=0.6)
    session, adapter, chat = make(texts=[text], interruptions=quick, **kw)  # type: ignore[arg-type]
    asyncio.create_task(session.run())  # noqa: RUF006 - ended by session.leave()
    await until(lambda: session.state is State.LIVE)
    if people:
        adapter.push(ParticipantsChanged(people))
        await until(lambda: session._participants == people)
    adapter.push(Playback(playing=True))
    await until(lambda: session._playing)
    adapter.push(*utterance_frames("other", seconds=1.5))
    await until(lambda: adapter.pauses >= 1, within=4)
    return session, adapter, chat


async def test_noise_over_the_voice_holds_it_then_carries_on() -> None:
    session, adapter, _ = await talked_over("")  # no words came of it
    await until(lambda: adapter.resumes >= 1, within=4)
    assert adapter.flushes == 0
    await session.leave()


async def test_a_reaction_over_the_voice_carries_on() -> None:
    session, adapter, chat = await talked_over("Mm-hm, yeah.")
    await until(lambda: adapter.resumes >= 1, within=4)
    assert adapter.flushes == 0
    assert chat.requests == []
    await session.leave()


async def test_a_stop_phrase_yields_without_a_reply() -> None:
    session, adapter, chat = await talked_over("Wait, hold on.")
    await until(lambda: adapter.flushes >= 1, within=4)
    await asyncio.sleep(0.3)
    assert adapter.resumes == 0
    assert chat.requests == []
    await session.leave()


async def test_side_talk_over_the_voice_yields_the_floor() -> None:
    session, adapter, _chat = await talked_over("Bob, can you check the deploy logs later?")
    await until(lambda: adapter.flushes >= 1, within=4)
    assert adapter.resumes == 0
    await session.leave()


async def test_a_line_for_it_over_the_voice_yields_and_answers() -> None:
    session, adapter, chat = await talked_over(
        "Nova, what about the tests?", chat=ScriptedChat([say("They pass.")])
    )
    await until(lambda: adapter.flushes >= 1 and len(chat.requests) == 1, within=4)
    await session.leave()


async def test_its_own_echo_is_not_heard_as_someone_talking() -> None:
    session, adapter, _chat = make(texts=["the build is green and the tests pass"])
    session._transcript.add(
        Line(session._clock.now(), "Nova", "The build is green and the tests pass.", True)
    )
    run = asyncio.create_task(session.run())
    adapter.push(Playback(playing=True), *utterance_frames("other", seconds=1.5))
    await until(lambda: session._svc.transcriber.calls == 1, within=4)  # type: ignore[attr-defined]
    await asyncio.sleep(0.2)
    assert [ln.speaker for ln in session._transcript.lines()] == ["Nova"]
    await session.leave()
    await run


async def test_not_interruptible_keeps_talking_over_noise() -> None:
    session, adapter, _ = make(texts=[""])
    session.interruptible = False
    run = asyncio.create_task(session.run())
    adapter.push(Playback(playing=True))
    await until(lambda: session._playing)
    adapter.push(*utterance_frames("other", seconds=1.5))
    await asyncio.sleep(1.5)
    assert adapter.pauses == 0
    assert adapter.flushes == 0
    await session.leave()
    await run


async def test_presence_leaves_when_nobody_comes() -> None:
    session, _, _ = make(presence=PresencePolicy(join_grace_s=0.5, empty_grace_s=60))
    assert await asyncio.wait_for(session.run(), 5) == "nobody joined"


async def test_presence_leaves_an_emptied_room_but_resident_stays() -> None:
    policy = PresencePolicy(join_grace_s=60, empty_grace_s=0.5)
    session, adapter, _ = make(presence=policy)
    adapter.push(ParticipantsChanged(("Ana",)))
    run = asyncio.create_task(session.run())
    await asyncio.sleep(0.3)
    adapter.push(ParticipantsChanged(()))
    assert await asyncio.wait_for(run, 5) == "room empty"

    resident, adapter2, _ = make(presence=policy, mode="resident")
    adapter2.push(ParticipantsChanged(("Ana",)), ParticipantsChanged(()))
    run2 = asyncio.create_task(resident.run())
    await asyncio.sleep(1.5)
    assert resident.state is State.LIVE
    await resident.leave()
    await run2


async def test_kicked_ends_the_session() -> None:
    session, adapter, _ = make()
    run = asyncio.create_task(session.run())
    await until(lambda: session.state is State.LIVE)
    adapter.push(Left("kicked"))
    assert await asyncio.wait_for(run, 5) == "kicked"


async def test_join_failure_is_reported() -> None:
    session, adapter, _ = make()
    adapter.fail_join = True
    assert (await session.run()).startswith("join failed")
    assert session.state is State.ENDED


async def test_leave_tool_leaves_after_speaking() -> None:
    chat = ScriptedChat([say("Bye!") + tool_call("leave_meeting", '{"reason": "asked"}', index=1)])
    session, adapter, _ = make(texts=["Nova, you can go now"], chat=chat)
    run = asyncio.create_task(session.run())
    adapter.push(*utterance_frames())
    await until(lambda: len(adapter.played) > 0)
    adapter.push(Playback(True), Playback(False))
    assert await asyncio.wait_for(run, 5) == "asked to leave"


async def test_briefing_from_the_main_agent_shapes_the_prompt() -> None:
    brief = Briefing("Nova", "You are Nova, the real one.", "WHAT YOU REMEMBER\n- [org] deploys")
    chat = ScriptedChat([say("Hi!")])
    session, adapter, _ = make(
        texts=["Nova, hello"], chat=chat, agent=RecordingAgentLink(briefing=brief)
    )
    run = asyncio.create_task(session.run())
    adapter.push(*utterance_frames())
    await until(lambda: len(chat.requests) > 0)
    system = chat.requests[0].messages[0]["content"]
    assert system.startswith("You are Nova, the real one.")
    assert "- [org] deploys" in system
    await session.leave()
    await run


async def test_posts_meeting_notes_only_to_allowed_channels() -> None:
    brief = Briefing("Nova", "You are Nova.", "", notes_channels=("standup",))
    link = RecordingAgentLink(briefing=brief)
    chat = ScriptedChat(
        [
            [
                *tool_call("speak", json.dumps({"text": "On it."}), 0),
                *tool_call(
                    "post_meeting_notes", json.dumps({"channel": "general", "kind": "both"}), 1
                ),
                *tool_call(
                    "post_meeting_notes", json.dumps({"channel": "standup", "kind": "summary"}), 2
                ),
            ]
        ]
    )
    session, adapter, _ = make(texts=["Nova, post the notes to standup"], chat=chat, agent=link)
    run = asyncio.create_task(session.run())
    adapter.push(ParticipantsChanged(("Bob", "Nova")), ParticipantsChanged(("Cy",)))
    adapter.push(*utterance_frames())
    await until(lambda: len(link.notes) == 1)
    assert link.notes_people[0] == ["Bob", "Cy"], "everyone seen, never the persona"
    tools = {t["function"]["name"]: t for t in chat.requests[0].tools}
    assert tools["post_meeting_notes"]["function"]["parameters"]["properties"]["channel"][
        "enum"
    ] == ["standup"]
    channel, kind, lines = link.notes[0]
    assert (channel, kind) == ("standup", "summary")
    assert lines[0]["text"] == "Nova, post the notes to standup"
    posting = session.status()["notes"]
    assert posting is not None
    assert (posting["state"], posting["channel"]) == ("posting", "standup")
    assert session.on_delegation_result(DelegationResult("t1", True, "posted"))
    assert session.status()["notes"]["state"] == "posted"
    await session.leave()
    await run
    assert session.status()["ended_at"] is not None


async def test_notes_state_failed_when_the_agent_reports_failure_or_is_unreachable() -> None:
    brief = Briefing("Nova", "You are Nova.", "", notes_channels=("standup",))
    session, _, _ = make(agent=RecordingAgentLink(briefing=brief))
    assert session.status()["notes"] is None
    session._transcript.add(Line(session._clock.now(), "Ana", "hello", False))
    await session.post_notes("standup", "summary")
    assert session.on_delegation_result(DelegationResult("t1", False, "no such channel"))
    assert session.status()["notes"]["state"] == "failed"

    down, _, _ = make(agent=RecordingAgentLink(fail=True))
    down._transcript.add(Line(down._clock.now(), "Ana", "hello", False))
    with pytest.raises(DelegationError):
        await down.post_notes("standup", "summary")
    assert down.status()["notes"]["state"] == "failed"


async def test_notes_are_posted_only_when_asked_and_once() -> None:
    brief = Briefing("Nova", "You are Nova.", "", notes_channels=("standup",))
    link = RecordingAgentLink(briefing=brief)
    post = json.dumps({"channel": "standup", "kind": "summary"})
    chat = ScriptedChat(
        [
            tool_call("post_meeting_notes", post),  # a goodbye: nobody asked
            tool_call("post_meeting_notes", post),  # asked: posted
            tool_call("post_meeting_notes", post),  # asked again: once is enough
        ]
    )
    session, adapter, _ = make(
        texts=["Nova, have a nice day", "Nova, post the notes", "Nova, post the notes"],
        chat=chat,
        agent=link,
    )
    run = asyncio.create_task(session.run())
    for n in (1, 2, 3):
        adapter.push(*utterance_frames())
        await until(lambda n=n: len(chat.requests) >= n)
        await asyncio.sleep(0.05)
    offered = [{t["function"]["name"] for t in r.tools} for r in chat.requests]
    assert "post_meeting_notes" not in offered[0]
    assert "post_meeting_notes" in offered[1]
    assert "post_meeting_notes" not in offered[2]
    assert len(link.notes) == 1
    await session.leave()
    await run


async def test_delegation_is_labeled_unverified_and_results_come_back() -> None:
    link = RecordingAgentLink()
    chat = ScriptedChat(
        [
            tool_call("delegate", json.dumps({"task": "Open a ticket for the login bug"})),
            say("Done, the ticket is open."),
        ]
    )
    session, adapter, _ = make(
        texts=["Nova, open a ticket for the login bug"], chat=chat, agent=link
    )
    run = asyncio.create_task(session.run())
    adapter.push(*utterance_frames())
    await until(lambda: len(link.requests) == 1)
    req = link.requests[0]
    assert req.requested_by == "Someone"  # no speaker evidence in this test → not a name
    assert req.platform == "fake"
    tools = {t["function"]["name"] for t in chat.requests[0].tools}
    assert "delegate" in tools
    assert session.on_delegation_result(DelegationResult("t1", True, "OPS-1 created"))
    assert not session.on_delegation_result(DelegationResult("t1", True, "replayed"))
    await until(lambda: len(chat.requests) == 2)  # "On it" was said at once; then the result
    assert "OPS-1 created" in chat.requests[-1].messages[-1]["content"]
    await session.leave()
    await run


async def test_no_delegate_tool_without_a_link() -> None:
    chat = ScriptedChat([tool_call("stay_silent", "{}")])
    session, adapter, _ = make(texts=["Nova?"], chat=chat)
    run = asyncio.create_task(session.run())
    adapter.push(*utterance_frames())
    await until(lambda: len(chat.requests) == 1)
    assert "delegate" not in {t["function"]["name"] for t in chat.requests[0].tools}
    await session.leave()
    await run


@pytest.mark.parametrize("eagerness", [-5, 0, 3.5, 99])
def test_eagerness_is_clamped(eagerness: float) -> None:
    session, _, _ = make()
    session.set_eagerness(eagerness)
    assert 0 <= session.eagerness <= 10


class SlowStarter:
    """Turn detector: the first part of each turn sounds unfinished."""

    def __init__(self) -> None:
        self.calls = 0

    async def complete_probability(self, audio: object) -> float:
        self.calls += 1
        return 0.1 if self.calls % 2 else 0.9


async def test_paused_sentence_becomes_one_turn() -> None:
    from dataclasses import replace

    from cumulus.hearing.turns import TurnAssembler

    chat = ScriptedChat([say("Sure!")])
    session, adapter, _ = make(texts=["Nova, can you check the logs?"], chat=chat)
    detector = SlowStarter()
    session._svc = replace(session._svc, turns=TurnAssembler(detector, hold_s=3.0))
    run = asyncio.create_task(session.run())
    # "Nova, can you…" [pause] "…check the logs?"
    adapter.push(*utterance_frames("s1", seconds=0.8), *utterance_frames("s1", seconds=0.8))
    await until(lambda: len(adapter.played) > 0)
    assert detector.calls == 2
    assert session.status()["utterances_heard"] == 1, "two parts, one turn"
    await session.leave()
    await run


class NeverDone:
    async def complete_probability(self, audio: object) -> float:
        return 0.1  # every turn is held until it times out


async def test_held_turn_keeps_its_speaker() -> None:
    from dataclasses import replace

    from cumulus.hearing.turns import TurnAssembler

    session, adapter, _ = make(texts=["Bob, is the export fixed?"], chat=ScriptedChat())
    session._svc = replace(session._svc, turns=TurnAssembler(NeverDone(), hold_s=0.5))
    run = asyncio.create_task(session.run())
    adapter.push(*(replace(f, participant="Ana") for f in utterance_frames("s1")))
    await until(lambda: session.status()["utterances_heard"] == 1)
    assert session.transcript()["lines"][0]["speaker"] == "Ana"
    await session.leave()
    await run


def test_a_lone_opener_trick_is_not_repeated_right_away() -> None:
    session, _, _ = make()
    session._fire_cue("wave", first=True)
    session._fire_cue("wave", first=True)  # the next reply opens with the same wave
    assert session._avatar.snapshot().trick == "wave"
    assert len(session._avatar._pending) == 0, "the repeat was skipped"
    session._fire_cue("wave", first=False)  # part of a requested show: it plays
    assert len(session._avatar._pending) == 1


async def test_cut_off_keeps_what_was_said_and_what_was_still_to_come() -> None:
    text = "{wave} First part here. Second part comes next. Third part at the end."
    chat = ScriptedChat([tool_call("speak", json.dumps({"text": text}))])
    session, adapter, _ = make(texts=["Nova, tell me a story"], chat=chat)
    run = asyncio.create_task(session.run())
    adapter.push(*utterance_frames())
    await until(lambda: len(adapter.played) > 0)
    await until(lambda: any(ln["self"] for ln in session.transcript()["lines"]))
    said = [ln["text"] for ln in session.transcript()["lines"] if ln["self"]]
    assert said == ["First part here. Second part comes next. Third part at the end."], "no cues"
    adapter.push(Playback(True))
    await asyncio.sleep(0.3)  # a word or so of the first part (~0.75 s of tones) has played
    await session.hush()
    (line,) = [ln for ln in session.transcript()["lines"] if ln["self"]]
    heard = line["text"].removesuffix(" [cut off]")
    assert heard != line["text"]
    assert 1 <= len(heard.split()) <= 2, "counted to the word, not the whole sentence"
    assert f"{heard} {line['unsaid']}" == said[0], "nothing lost between said and unsaid"
    brain_view = session._transcript.render("Nova")
    assert f'still unsaid: "{line["unsaid"]}"' in brain_view
    await session.leave()
    await run


def test_remainder_lines_up_heard_words_loosely() -> None:
    from cumulus.session.session import remainder

    planned = "Sure — the build is green 🎉. Next, the **deploy** steps."
    assert remainder(planned, "Sure — the build is green .") == "Next, the **deploy** steps."
    assert remainder(planned, "") == planned
    assert remainder(planned, planned) == ""
    assert remainder(planned, "Something else entirely") == planned


async def test_its_own_tile_is_not_company() -> None:
    session, adapter, _ = make()
    run = asyncio.create_task(session.run())
    adapter.push(ParticipantsChanged(("Ana", "Nova")))
    await until(lambda: session.status()["participants"] == 1)
    assert session.status()["participant_names"] == ["Ana"]
    adapter.push(ParticipantsChanged(("Nova",)))
    await until(lambda: session.status()["participants"] == 0)
    await session.leave()
    await run


async def test_an_asked_task_always_gets_an_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    import cumulus.session.session as session_mod

    monkeypatch.setattr(session_mod, "_task_timers", lambda budget: (0.3, 4.0))
    link = RecordingAgentLink()
    chat = ScriptedChat([tool_call("delegate", json.dumps({"task": "Check the export"}))])
    session, adapter, _ = make(texts=["Nova, check the export"], chat=chat, agent=link)
    run = asyncio.create_task(session.run())
    adapter.push(*utterance_frames())
    await until(lambda: len(link.requests) == 1)
    assert link.requests[0].time_budget_s == 90.0, "someone is waiting: a budget by default"
    # The main agent never answers: first "still on it", then "taking too long" — never silence.
    await until(lambda: len(chat.requests) >= 3, within=12)
    reasons = [str(r.messages[-1]["content"]) for r in chat.requests[1:3]]
    assert "still running" in reasons[0]
    assert "taking too long" in reasons[1]
    for r in chat.requests[1:3]:
        assert "stay_silent" not in {t["function"]["name"] for t in r.tools}
    assert session.status()["tasks"][0]["state"] == "failed"
    await session.leave()
    await run


async def test_named_and_only_delegating_still_says_something() -> None:
    link = RecordingAgentLink()
    chat = ScriptedChat([tool_call("delegate", json.dumps({"task": "Check the export"}))])
    session, adapter, _ = make(texts=["Nova, check the export"], chat=chat, agent=link)
    run = asyncio.create_task(session.run())
    adapter.push(ParticipantsChanged(("Ana", "Bob")), *utterance_frames())
    await until(lambda: len(adapter.played) > 0)
    # In a group a (maybe misheard) name doesn't force words, but a task taken on is
    # always acknowledged.
    said = [ln["text"] for ln in session.transcript()["lines"] if ln["self"]]
    assert said == ["On it, I'm checking that now."]
    await session.leave()
    await run


class FailingChat:
    def __init__(self) -> None:
        self.requests: list[object] = []

    async def stream(self, request: object, fields: object) -> AsyncIterator[object]:
        from cumulus.brain.llm import LlmError

        self.requests.append(request)
        raise LlmError("model down")
        yield  # pragma: no cover - makes this an async generator


async def test_a_failed_model_call_never_ignores_someone() -> None:
    session, adapter, _ = make(texts=["Nova, are you there?"], chat=FailingChat())  # type: ignore[arg-type]
    run = asyncio.create_task(session.run())
    adapter.push(*utterance_frames())
    await until(lambda: len(adapter.played) > 0)
    said = [ln["text"] for ln in session.transcript()["lines"] if ln["self"]]
    assert said == ["Sorry, I lost that for a second. Could you say it again?"]
    await session.leave()
    await run


async def test_asked_to_leave_without_words_says_goodbye_not_sorry() -> None:
    chat = ScriptedChat([tool_call("leave_meeting", '{"reason": "asked"}')])
    session, adapter, _ = make(texts=["Nova, you can leave now"], chat=chat)
    run = asyncio.create_task(session.run())
    adapter.push(*utterance_frames())
    assert await asyncio.wait_for(run, 12) == "asked to leave"
    said = [ln["text"] for ln in session.transcript()["lines"] if ln["self"]]
    assert said == ["Okay, bye!"]
    assert adapter.played, "the goodbye was voiced before leaving"


async def test_leave_needs_someone_to_ask_for_it() -> None:
    chat = ScriptedChat([tool_call("leave_meeting", '{"reason": "done"}')])
    session, adapter, _ = make(texts=["Nova, go ahead and check the logs"], chat=chat)
    run = asyncio.create_task(session.run())
    adapter.push(*utterance_frames())
    await until(lambda: len(chat.requests) == 1)
    await asyncio.sleep(1.5)
    assert session.state is State.LIVE, "'go ahead' is not 'leave'"
    said = [ln["text"] for ln in session.transcript()["lines"] if ln["self"]]
    assert said == ["Sorry, I lost that for a second. Could you say it again?"]
    await session.leave()
    await run


async def test_speaking_again_stops_the_old_answer() -> None:
    long = say("One. Two. Three. Four. Five. Six. Seven. Eight. Nine. Ten. Eleven. Twelve.")
    chat = ScriptedChat([long, say("Sure, the latest one.")])
    session, adapter, _ = make(
        texts=["Nova, count for me", "Nova, actually just the latest one"], chat=chat
    )
    run = asyncio.create_task(session.run())
    adapter.push(*utterance_frames())
    await until(lambda: len(adapter.played) > 0)
    adapter.push(Playback(True))
    flushes = adapter.flushes
    adapter.push(*utterance_frames("s2"))
    await until(lambda: len(chat.requests) == 2)
    assert adapter.flushes > flushes, "the old answer was cut, not finished"
    await session.leave()
    await run


async def test_fallback_lines_come_from_the_persona() -> None:
    from dataclasses import replace

    from cumulus.config.settings import PersonaPhrases

    chat = ScriptedChat([tool_call("delegate", json.dumps({"task": "x"}))])
    session, adapter, _ = make(texts=["Nova, check x"], chat=chat, agent=RecordingAgentLink())
    persona = session._svc.persona.model_copy(
        update={"phrases": PersonaPhrases(handed_off="Ich schaue nach.")}
    )
    session._svc = replace(session._svc, persona=persona)
    run = asyncio.create_task(session.run())
    adapter.push(*utterance_frames())
    await until(lambda: any(ln["self"] for ln in session.transcript()["lines"]))
    said = [ln["text"] for ln in session.transcript()["lines"] if ln["self"]]
    assert said == ["Ich schaue nach."]
    await session.leave()
    await run


async def test_the_evil_trick_takes_the_stage_before_the_words() -> None:
    text = "{evil} Mwahaha, I will ask for tests on every merge request!"
    chat = ScriptedChat([tool_call("speak", json.dumps({"text": text}))])
    session, adapter, _ = make(texts=["Nova, turn evil"], chat=chat)
    run = asyncio.create_task(session.run())
    adapter.push(*utterance_frames())
    await until(lambda: len(adapter.played) >= 2)
    first = adapter.played[0].pcm
    assert first == bytes(len(first)), "the spin plays first, in silence"
    assert len(first) / 2 / 16_000 >= 4.0
    await until(lambda: any(s.trick == "evil" for s in adapter.avatars))
    await session.leave()
    await run


class SlowChat(ScriptedChat):
    """Each reply takes a while, like a busy shared model."""

    async def stream(self, request, streaming_fields):  # type: ignore[no-untyped-def]
        await asyncio.sleep(0.8)
        async for ev in super().stream(request, streaming_fields):
            yield ev


async def test_a_new_line_never_cancels_the_turn_in_progress() -> None:
    chat = SlowChat([say("First answer."), say("Second answer.")])
    session, adapter, _ = make(texts=["Nova, first question", "Nova, second question"], chat=chat)
    run = asyncio.create_task(session.run())
    adapter.push(
        ParticipantsChanged(("Ana", "Bob")), *utterance_frames("s1"), *utterance_frames("s2")
    )
    await until(lambda: len(chat.requests) == 2, within=10)
    said = [ln["text"] for ln in session.transcript()["lines"] if ln["self"]]
    assert said[0] == "First answer.", "the first turn finished instead of being cancelled"
    assert "Nova, second question" in chat.requests[1].messages[-1]["content"]
    await session.leave()
    await run


class TimeoutChat:
    def __init__(self) -> None:
        self.requests: list[object] = []

    async def stream(self, request: object, fields: object) -> AsyncIterator[object]:
        from cumulus.brain.llm import LlmError

        self.requests.append(request)
        raise LlmError("chat completion failed: ReadTimeout")
        yield  # pragma: no cover


async def test_a_timed_out_listening_turn_does_not_end_the_meeting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import cumulus.session.session as session_mod

    monkeypatch.setattr(session_mod, "LISTEN_QUIET_S", 0.2)
    chat = TimeoutChat()
    session, adapter, _ = make(texts=["Ana, any idea?"], chat=chat)  # type: ignore[arg-type]
    run = asyncio.create_task(session.run())
    adapter.push(ParticipantsChanged(("Ana", "Bob")), *utterance_frames())
    await until(lambda: len(chat.requests) >= 1, within=8)
    await asyncio.sleep(0.5)
    assert session.state is State.LIVE
    await session.leave()
    assert await run == "requested"


async def test_speak_now_makes_it_say_what_is_owed() -> None:
    chat = ScriptedChat([say("Sorry, the answer is forty-two.")])
    session, adapter, _ = make(chat=chat)
    run = asyncio.create_task(session.run())
    await until(lambda: session.state is State.LIVE)
    assert session.speak_now()
    await until(lambda: len(adapter.played) > 0)
    request = chat.requests[0]
    assert "asked you to speak now" in request.messages[-1]["content"]
    names = {t["function"]["name"] for t in request.tools}
    assert "stay_silent" not in names, "a nudge to speak must not end in silence"
    await session.set_muted(True)
    assert not session.speak_now()
    await session.leave()
    await run


async def test_a_switched_brain_answers_the_next_turn() -> None:
    from cumulus.config.settings import BrainOption

    brain = BrainSettings(
        endpoint="x",
        model="big",
        priority=-10,
        options={"tiny": BrainOption(model="tiny", extra_body={"top_p": 0.9})},
    )
    chat = ScriptedChat([say("One."), say("Two.")])
    session, _adapter, _ = make(chat=chat, brain=brain)
    run = asyncio.create_task(session.run())
    await until(lambda: session.state is State.LIVE)
    assert session.speak_now()
    await until(lambda: len(chat.requests) == 1)
    assert (chat.requests[0].model, chat.requests[0].priority) == ("big", -10)
    session.set_brain("tiny")
    assert session.speak_now()
    await until(lambda: len(chat.requests) == 2)
    request = chat.requests[1]
    assert (request.model, request.priority, request.body()["top_p"]) == ("tiny", None, 0.9)
    await session.leave()
    await run


async def test_transcript_lines_carry_stable_numbers_for_revisions() -> None:
    session, _, _ = make()
    for i in range(3):
        session._transcript.add(Line(session._clock.now(), "Ana", f"line {i}"))
    page = session.transcript(since=1)
    assert [ln["n"] for ln in page["lines"]] == [1, 2]
    assert page["next"] == 3


async def test_a_slow_answer_gets_a_thinking_sound_first(monkeypatch: pytest.MonkeyPatch) -> None:
    from dataclasses import replace

    import cumulus.session.session as session_module

    monkeypatch.setattr(session_module, "FLOOR_GAP_S", 0.1)  # the filler fires at 0.3 s here

    chat = SlowChat([say("The answer is four.")])  # 0.8 s before any words
    session, adapter, _ = make(texts=["Nova, what is two plus two?"], chat=chat)
    session._cfg = replace(
        session._cfg, brain=session._cfg.brain.model_copy(update={"filler_after_s": 0.3})
    )
    run = asyncio.create_task(session.run())
    adapter.push(*utterance_frames())
    await until(lambda: len([ln for ln in session.transcript()["lines"] if ln["self"]]) == 2)
    said = [ln["text"] for ln in session.transcript()["lines"] if ln["self"]]
    assert said == ["Hmm, let me think.", "The answer is four."]
    await session.leave()
    await run


async def test_a_quick_answer_needs_no_thinking_sound() -> None:
    chat = ScriptedChat([say("Four.")])
    session, adapter, _ = make(texts=["Nova, what is two plus two?"], chat=chat)
    run = asyncio.create_task(session.run())
    adapter.push(*utterance_frames())
    await until(lambda: any(ln["self"] for ln in session.transcript()["lines"]))
    await asyncio.sleep(0.2)
    said = [ln["text"] for ln in session.transcript()["lines"] if ln["self"]]
    assert said == ["Four."]
    await session.leave()
    await run


async def test_a_bare_name_in_a_group_always_gets_an_answer() -> None:
    # 2026-11-05: "Nova." in a full room went unanswered three times.
    chat = ScriptedChat([say("Yes?")])
    session, adapter, _ = make(texts=["Nova."], chat=chat)
    run = asyncio.create_task(session.run())
    adapter.push(ParticipantsChanged(("Ana", "Bob", "Cy")), *utterance_frames())
    await until(lambda: len(adapter.played) > 0)
    assert session.status()["recent_decisions"][-1]["rule"] == "summons"
    offered = {t["function"]["name"] for t in chat.requests[0].tools}
    assert "stay_silent" not in offered
    await session.leave()
    await run


async def test_muted_by_someone_in_the_call_it_unmutes_only_when_called() -> None:
    from cumulus.adapters.base import MicState

    chat = ScriptedChat([say("I'm back.")])
    session, adapter, _ = make(texts=["Lunch is at noon.", "Nova, are you there?"], chat=chat)
    run = asyncio.create_task(session.run())
    adapter.push(ParticipantsChanged(("Ana", "Bob")), MicState(False))
    await until(lambda: session.status()["room_muted"])
    adapter.push(*utterance_frames())
    await until(lambda: len(session.status()["recent_decisions"]) == 1)
    assert adapter.unmutes == 0, "talk near it is not a reason to come back"
    adapter.push(*utterance_frames("s2"))
    await until(lambda: len(adapter.played) > 0)
    assert adapter.unmutes == 1
    assert not session.status()["room_muted"]
    await session.leave()
    await run


class ScriptedDecider:
    """Answers the line questions from a table: {question: probability or choice}."""

    def __init__(self, **answers: float | str) -> None:
        self.answers = answers
        self.asked: list[set[str]] = []

    async def decide(
        self, state: dict[str, object], questions: dict[str, Question]
    ) -> dict[str, Answer]:
        self.asked.append(set(questions))
        out: dict[str, Answer] = {}
        for name in questions:
            a = self.answers.get(name, 0.0 if name != "english" else 1.0)
            out[name] = Answer(choice=a) if isinstance(a, str) else Answer(probability=a)
        return out


async def test_the_decider_drops_a_line_it_hears_as_another_language() -> None:
    dec = ScriptedDecider(english=0.05)
    session, adapter, _ = make(texts=["Lawli eight enough eyed Lyani diamond"], decider=dec)
    run = asyncio.create_task(session.run())
    adapter.push(ParticipantsChanged(("Ana", "Bob")), *utterance_frames())
    await until(lambda: len(dec.asked) == 1)
    await asyncio.sleep(0.1)
    assert session._transcript.lines() == ()
    await session.leave()
    await run


async def test_the_decider_keeps_it_talking_through_a_backchannel() -> None:
    dec = ScriptedDecider(overlap="backchannel")
    session, adapter, _ = await talked_over("Okay, interesting, go on.", decider=dec)
    await until(lambda: adapter.resumes >= 1, within=4)
    assert adapter.flushes == 0
    assert "overlap" in dec.asked[0]
    await session.leave()


async def test_one_on_one_a_backchannel_over_the_voice_carries_on() -> None:
    # One-on-one every line is "to it", but an "okay" said over its voice is not a
    # question: cutting itself off to answer it was the most common cut-off.
    dec = ScriptedDecider(overlap="backchannel")
    session, adapter, chat = await talked_over("Okay.", people=("Ana",), decider=dec)
    await until(lambda: adapter.resumes >= 1, within=4)
    assert adapter.flushes == 0
    assert chat.requests == []
    await session.leave()


async def test_one_on_one_without_a_decider_a_reaction_carries_on() -> None:
    session, adapter, chat = await talked_over("Mm-hm, yeah.", people=("Ana",))
    await until(lambda: adapter.resumes >= 1, within=4)
    assert adapter.flushes == 0
    assert chat.requests == []
    await session.leave()


async def test_one_on_one_a_real_question_over_the_voice_still_yields() -> None:
    dec = ScriptedDecider(overlap="to_assistant")
    session, adapter, chat = await talked_over(
        "Which cluster is that on?",
        people=("Ana",),
        decider=dec,
        chat=ScriptedChat([say("The QA one.")]),
    )
    await until(lambda: adapter.flushes >= 1 and len(chat.requests) == 1, within=4)
    await session.leave()


async def test_a_short_quip_over_the_voice_carries_on() -> None:
    dec = ScriptedDecider(overlap="side_talk")
    session, adapter, _ = await talked_over("Ha, classic Bob.", decider=dec)
    await until(lambda: adapter.resumes >= 1, within=4)
    assert adapter.flushes == 0
    await session.leave()


async def test_a_real_side_conversation_over_the_voice_still_yields() -> None:
    dec = ScriptedDecider(overlap="side_talk")
    session, adapter, _ = await talked_over(
        "Bob, did you push the fix for the storage driver yet?", decider=dec
    )
    await until(lambda: adapter.flushes >= 1, within=4)
    assert adapter.resumes == 0
    await session.leave()


async def test_wait_with_a_question_is_answered_not_just_a_stop() -> None:
    dec = ScriptedDecider(overlap="to_assistant")
    session, adapter, chat = await talked_over(
        "Wait, which cluster?",
        people=("Ana",),
        decider=dec,
        chat=ScriptedChat([say("The QA one.")]),
    )
    await until(lambda: adapter.flushes >= 1 and len(chat.requests) == 1, within=4)
    await session.leave()


async def test_said_over_it_to_it_yields_and_answers() -> None:
    dec = ScriptedDecider(overlap="to_assistant")
    session, adapter, chat = await talked_over(
        "Hmm, are you sure about that?", decider=dec, chat=ScriptedChat([say("Let me check.")])
    )
    await until(lambda: adapter.flushes >= 1 and len(chat.requests) == 1, within=4)
    assert session.status()["recent_decisions"][-1]["rule"] == "overlap"
    await session.leave()


async def test_the_decider_decides_what_a_goodbye_is() -> None:
    dec = ScriptedDecider(goodbye=0.95)
    session, adapter, _ = make(texts=["Alright, cheers everyone."], decider=dec)
    run = asyncio.create_task(session.run())
    adapter.push(ParticipantsChanged(("Ana", "Bob")), *utterance_frames())
    await until(lambda: session._goodbye_at is not None)
    await session.leave()
    await run


async def test_take_your_time_lifts_the_task_budget() -> None:
    link = RecordingAgentLink()
    args = {"task": "Dig into why the nightly fails", "take_your_time": True}
    chat = ScriptedChat([tool_call("delegate", json.dumps(args))])
    session, adapter, _ = make(texts=["Nova, take your time on the nightly"], chat=chat, agent=link)
    run = asyncio.create_task(session.run())
    adapter.push(*utterance_frames())
    await until(lambda: len(link.requests) == 1)
    assert link.requests[0].time_budget_s is None
    await session.leave()
    await run


def test_task_timers_follow_the_budget() -> None:
    from cumulus.session.session import _task_timers

    nudge, give_up = _task_timers(90.0)
    assert 90 < nudge < give_up
    assert give_up >= 180
    assert _task_timers(None)[1] > give_up


async def test_unasked_work_in_a_group_raises_a_hand_and_waits_to_be_invited() -> None:
    chat = ScriptedChat([say("The nightly failed on the cleanup job.")])
    session, adapter, _ = make(texts=["Nova?"], chat=chat)
    run = asyncio.create_task(session.run())
    adapter.push(ParticipantsChanged(("Ana", "Bob")))
    await until(lambda: session.status()["participants"] == 2)
    session._tickets["t1"] = "why did the nightly fail"
    session._quiet_tickets.add("t1")
    session.on_delegation_result(DelegationResult("t1", True, "The cleanup job timed out."))
    await until(lambda: session.status()["hand_raised"])
    await until(lambda: any(s.base == "raised" for s in adapter.avatars))
    assert chat.requests == [], "a raised hand never talks by itself"
    adapter.push(*utterance_frames())
    await until(lambda: len(adapter.played) > 0)
    notes = str(chat.requests[0].messages)
    assert "Your hand is up" in notes
    assert "cleanup job timed out" in notes
    await until(lambda: not session.status()["hand_raised"])
    await session.leave()
    await run


async def test_listening_turns_prepare_topics_that_an_invitation_uses() -> None:
    topics = [{"headline": "Nightly cleanup", "say": "The nightly fails in the cleanup job."}]
    chat = ScriptedChat(
        [
            tool_call("note_topics", json.dumps({"topics": topics})),
            say("Yes: the nightly fails in the cleanup job."),
        ]
    )
    session, adapter, _ = make(texts=["Nova, anything to add?"], chat=chat)
    run = asyncio.create_task(session.run())
    adapter.push(ParticipantsChanged(("Ana", "Bob")))
    await until(lambda: session.status()["participants"] == 2)
    await session._listen_turn()
    assert session._topics
    assert session._topics[0][0] == "Nightly cleanup"
    listen_tools = {t["function"]["name"] for t in chat.requests[0].tools}
    assert "note_topics" in listen_tools
    assert "speak" not in listen_tools
    adapter.push(*utterance_frames())
    await until(lambda: len(adapter.played) > 0)
    assert "prepared while following the meeting" in str(chat.requests[1].messages)
    await session.leave()
    await run


def fixed_voice_book(path: Path, vector: list[float]) -> VoiceBook:
    """Voiceprints where every clip sounds like `vector`."""
    vec = np.asarray(vector, dtype=np.float32)
    return VoiceBook(path, lambda _audio: vec / np.linalg.norm(vec), "test-model")


def heard(session: Session) -> list[Line]:
    return [ln for ln in session._transcript.lines() if not ln.is_self]


async def test_one_on_one_lines_carry_the_other_persons_name(tmp_path: Path) -> None:
    session, adapter, _ = make(texts=["The deploy went fine."])
    run = asyncio.create_task(session.run())
    adapter.push(ParticipantsChanged(("Nova", "Ana")), *utterance_frames(seconds=1.2))
    await until(lambda: len(heard(session)) == 1)
    assert heard(session)[0].speaker == "Ana"
    await session.leave()
    await run


async def test_a_voice_learned_one_on_one_is_saved_when_the_meeting_ends(
    tmp_path: Path,
) -> None:
    book = fixed_voice_book(tmp_path / "voices.json", [1, 0, 0])
    session, adapter, _ = make(texts=["The deploy went fine."], voices=book)
    run = asyncio.create_task(session.run())
    adapter.push(ParticipantsChanged(("Ana",)), *utterance_frames(seconds=1.5))
    await until(lambda: len(heard(session)) == 1)
    await session.leave()
    await run
    again = fixed_voice_book(tmp_path / "voices.json", [1, 0, 0])
    assert [v["name"] for v in again.voices()] == ["Ana"]


async def test_a_known_voice_names_a_line_in_a_group(tmp_path: Path) -> None:
    book = fixed_voice_book(tmp_path / "voices.json", [1, 0, 0])
    book.enroll("Ana", np.asarray([1, 0, 0], dtype=np.float32), 20.0)
    session, adapter, _ = make(texts=["The deploy went fine."], voices=book)
    run = asyncio.create_task(session.run())
    adapter.push(ParticipantsChanged(("Ana", "Bob")), *utterance_frames(seconds=1.5))
    await until(lambda: len(heard(session)) == 1)
    assert heard(session)[0].speaker == "Ana"
    await session.leave()
    await run
