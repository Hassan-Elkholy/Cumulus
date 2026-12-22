"""The adapter contract: one meeting platform as a sense and a hand (ARCHITECTURE §2).

Adapters normalize a platform into `AdapterEvent`s and accept a few outputs.
Everything else is shared. New platforms implement `MeetingAdapter` and pass
the contract suite in `tests/contract/`.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Protocol

from cumulus.avatar.controller import AvatarSnapshot

HEARING_RATE = 16_000  # Hz, mono PCM16: what adapters deliver to the core


@dataclass(frozen=True, slots=True)
class MeetingTarget:
    platform: str
    url: str  # where to join: room URL, meeting link, channel id…
    display_name: str


@dataclass(frozen=True, slots=True)
class AdapterCapabilities:
    video_out: bool
    per_participant_audio: bool
    active_speaker: bool
    chat: bool = False


@dataclass(frozen=True, slots=True)
class PcmChunk:
    """A piece of the persona's voice: mono little-endian PCM16."""

    pcm: bytes
    rate: int
    utterance_id: str
    seq: int
    last: bool


# -- events --------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Joined:
    pass


@dataclass(frozen=True, slots=True)
class Left:
    reason: str  # "requested", "kicked", "ended", "disconnected", "error"


@dataclass(frozen=True, slots=True)
class ParticipantsChanged:
    names: tuple[str, ...]  # display labels, excluding ourselves; NOT identities


@dataclass(frozen=True, slots=True)
class ActiveSpeakers:
    names: tuple[str, ...]  # who the platform currently marks as speaking


@dataclass(frozen=True, slots=True)
class AudioFrames:
    stream_id: str
    seq: int
    pcm: bytes  # HEARING_RATE mono PCM16
    participant: str | None = None  # set only when the platform maps streams to people


@dataclass(frozen=True, slots=True)
class StreamEnded:
    stream_id: str


@dataclass(frozen=True, slots=True)
class Playback:
    """Ground truth from the output side: the persona's voice is (not) audible."""

    playing: bool


@dataclass(frozen=True, slots=True)
class RenderStats:
    fps: float
    frame_ms: float


@dataclass(frozen=True, slots=True)
class MicState:
    """Whether the meeting app is sending the persona's voice. False when the app's mic
    is off: muted by us, by the operator in the app, or by someone else in the call."""

    live: bool


@dataclass(frozen=True, slots=True)
class AdapterError:
    where: str
    message: str


AdapterEvent = (
    Joined
    | Left
    | ParticipantsChanged
    | ActiveSpeakers
    | AudioFrames
    | StreamEnded
    | Playback
    | RenderStats
    | MicState
    | AdapterError
)


class AdapterClosedError(RuntimeError):
    """The adapter is not in a meeting (never joined, left, or crashed)."""


class MeetingAdapter(Protocol):
    @property
    def capabilities(self) -> AdapterCapabilities: ...

    async def join(self, target: MeetingTarget) -> None:
        """Join and return once in the meeting. Emits `Joined`. Raises on failure."""
        ...

    async def leave(self) -> None:
        """Leave and release resources. Idempotent. Emits `Left("requested")`."""
        ...

    def events(self) -> AsyncIterator[AdapterEvent]:
        """The event stream. Ends after `Left`."""
        ...

    async def play_audio(self, chunk: PcmChunk) -> None: ...

    async def flush_audio(self) -> None:
        """Stop the persona's voice immediately (barge-in)."""
        ...

    async def show_avatar(self, snapshot: AvatarSnapshot) -> None: ...
