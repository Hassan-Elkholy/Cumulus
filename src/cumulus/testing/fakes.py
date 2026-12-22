"""Fakes for tests and demos. Shipped in the package so adapter and integration
authors can reuse them (CONVENTIONS §6: prefer fakes over mocks)."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field
from typing import Any

from cumulus.adapters.base import (
    AdapterCapabilities,
    AdapterClosedError,
    AdapterEvent,
    Joined,
    Left,
    MeetingTarget,
    MicState,
    PcmChunk,
)
from cumulus.agentlink.link import (
    Briefing,
    DelegationError,
    DelegationRequest,
    DelegationResult,
    NotesKind,
)
from cumulus.audio.vad import Floats
from cumulus.avatar.controller import AvatarSnapshot
from cumulus.brain.llm import ChatRequest, ContentDelta, StreamDone, StreamEvent
from cumulus.brain.toolstream import ToolCallAssembler
from cumulus.core.queue import EventQueue
from cumulus.hearing.stt import Transcription


class FakeAdapter:
    """A meeting you script: push events in, inspect what the persona did."""

    def __init__(self, fail_join: bool = False, join_delay_s: float = 0.0) -> None:
        self.capabilities = AdapterCapabilities(
            video_out=True, per_participant_audio=True, active_speaker=True
        )
        self._events: EventQueue[AdapterEvent] = EventQueue(10_000, droppable=lambda _: False)
        self.fail_join = fail_join
        self.join_delay_s = join_delay_s  # a slow lobby / waiting for a browser
        self.target: MeetingTarget | None = None
        self.played: list[PcmChunk] = []
        self.avatars: list[AvatarSnapshot] = []
        self.flushes = 0
        self.pauses = 0
        self.resumes = 0
        self.palettes: list[str] = []
        self.left = False
        self.unmutes = 0

    async def unmute_mic(self) -> bool:
        self.unmutes += 1
        self.push(MicState(True))
        return True

    def push(self, *events: AdapterEvent) -> None:
        for e in events:
            self._events.put(e)

    async def join(self, target: MeetingTarget) -> None:
        await asyncio.sleep(self.join_delay_s)
        if self.fail_join:
            raise ConnectionError("cannot reach meeting")
        self.target = target
        self.push(Joined())

    async def leave(self) -> None:
        if not self.left:
            self.left = True
            self.push(Left("requested"))
            self._events.close()

    def events(self) -> AsyncIterator[AdapterEvent]:
        return aiter(self._events)

    async def play_audio(self, chunk: PcmChunk) -> None:
        if self.left:
            raise AdapterClosedError("left")
        self.played.append(chunk)

    async def set_palette(self, name: str) -> None:
        self.palettes.append(name)

    async def flush_audio(self) -> None:
        self.flushes += 1

    async def pause_audio(self) -> None:
        self.pauses += 1

    async def resume_audio(self) -> None:
        self.resumes += 1

    async def show_avatar(self, snapshot: AvatarSnapshot) -> None:
        self.avatars.append(snapshot)


class ScriptedTranscriber:
    def __init__(self, texts: Sequence[str]) -> None:
        self._texts = list(texts)
        self.calls = 0

    async def transcribe(self, audio: Floats, hints: str = "") -> Transcription:
        self.calls += 1
        return Transcription(self._texts.pop(0) if self._texts else "")


def tool_call(name: str, arguments: str, index: int = 0) -> list[dict[str, object]]:
    """One complete tool call as OpenAI-style streamed deltas (split in two)."""
    mid = len(arguments) // 2
    return [
        {
            "index": index,
            "id": f"call{index}",
            "function": {"name": name, "arguments": arguments[:mid]},
        },
        {"index": index, "function": {"arguments": arguments[mid:]}},
    ]


@dataclass
class ScriptedChat:
    """Replies to each brain request with the next scripted list of tool-call deltas."""

    turns: list[list[dict[str, object]]] = field(default_factory=list)
    content: list[str] = field(default_factory=list)  # stray text to emit, per turn
    requests: list[ChatRequest] = field(default_factory=list)

    async def stream(
        self, request: ChatRequest, streaming_fields: dict[str, tuple[str, ...]]
    ) -> AsyncIterator[StreamEvent]:
        self.requests.append(request)
        deltas = self.turns.pop(0) if self.turns else tool_call("stay_silent", "{}")
        if self.content:
            yield ContentDelta(self.content.pop(0))
        asm = ToolCallAssembler(streaming_fields)
        for d in deltas:
            for ev in asm.feed([d]):
                yield ev
        for ev in asm.finish():
            yield ev
        yield StreamDone("tool_calls", None, None, None)


class RecordingAgentLink:
    def __init__(self, fail: bool = False, briefing: Briefing | None = None) -> None:
        self.requests: list[DelegationRequest] = []
        self.notes: list[tuple[str, str, list[dict[str, Any]]]] = []
        self.notes_people: list[list[str]] = []
        self.fail = fail
        self._briefing = briefing
        self._n = 0

    @property
    def can_delegate(self) -> bool:
        return True

    async def delegate(self, request: DelegationRequest) -> str:
        if self.fail:
            raise DelegationError("unreachable")
        self.requests.append(request)
        self._n += 1
        return f"t{self._n}"

    def results(self) -> AsyncIterator[DelegationResult]:
        raise NotImplementedError

    async def briefing(self) -> Briefing | None:
        return self._briefing

    async def post_notes(
        self,
        channel: str,
        kind: NotesKind,
        meeting: str,
        lines: Sequence[dict[str, Any]],
        participants: Sequence[str] = (),
    ) -> str:
        if self.fail:
            raise DelegationError("unreachable")
        self.notes.append((channel, kind, list(lines)))
        self.notes_people.append(list(participants))
        self._n += 1
        return f"t{self._n}"

    def deliver(self, result: DelegationResult) -> bool:
        return False
