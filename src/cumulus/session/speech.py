"""The persona's mouth: queued text chunks → TTS → adapter, with instant flush.

Text arrives sentence by sentence while the brain is still generating. Chunks
are synthesized in order. The page schedules the audio back to back, so the
next chunk is synthesized while the previous one plays.

Cues (an avatar trick between two sentences) ride in the same queue. Audio is
sent faster than it plays, so a cue fires when the audio sent before it has
had time to play, not when it is reached in the queue.

Pausing (someone talks over the persona) holds the page's audio where it is.
While paused the clock used for "what has played" stands still, so heard words,
cue timing and the rest all carry on from the same moment on resume.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import math
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

from cumulus.adapters.base import AdapterClosedError, MeetingAdapter, PcmChunk
from cumulus.core.log import event
from cumulus.voice.tts import SynthesisError, Synthesizer

log = logging.getLogger(__name__)

MAX_QUEUED_CHUNKS = 32
SECONDS_PER_CHAR = 0.065  # rough speaking rate, until a chunk's full length is known


@dataclass(frozen=True, slots=True)
class _Say:
    utterance_id: str
    text: str
    style: str | None


@dataclass(frozen=True, slots=True)
class _Cue:
    fire: Callable[[], None]


@dataclass(frozen=True, slots=True)
class _Pause:
    utterance_id: str
    seconds: float


@dataclass(slots=True)
class _Played:
    """A chunk sent to the page: when it starts and ends playing (loop time)."""

    utterance_id: str
    text: str
    start: float
    end: float
    complete: bool = False  # all its audio has been sent: `end` is exact

    def words_by(self, t: float) -> str:
        """The words of this chunk heard by time `t` (estimated within the chunk)."""
        if t < self.start:
            return ""
        words = self.text.split()
        length = self.end - self.start
        if not self.complete:
            length = max(length, len(self.text) * SECONDS_PER_CHAR)
        if length <= 0 or t >= self.start + length:
            return self.text
        heard = math.floor(len(words) * (t - self.start) / length)
        return " ".join(words[:heard])


class SpeechOut:
    def __init__(self, adapter: MeetingAdapter, synthesizer: Synthesizer) -> None:
        self._adapter = adapter
        self._tts = synthesizer
        self._queue: asyncio.Queue[_Say | _Cue | _Pause] = asyncio.Queue(MAX_QUEUED_CHUNKS)
        self._current: asyncio.Task[None] | None = None
        self._play_end = 0.0  # loop time when the audio sent so far finishes playing
        self._said: deque[_Played] = deque(maxlen=64)  # what was actually said, and when
        self._timers: dict[asyncio.TimerHandle, tuple[Callable[[], None], float]] = {}
        self._paused_at: float | None = None
        self._seq: dict[str, int] = {}
        self.chunks_spoken = 0

    def say(self, utterance_id: str, text: str, style: str | None) -> bool:
        """Queue a chunk. Returns False (and drops it) if the queue is full."""
        try:
            self._queue.put_nowait(_Say(utterance_id, text, style))
        except asyncio.QueueFull:
            event(log, "speech queue full; chunk dropped", logging.WARNING)
            return False
        return True

    def cue(self, fire: Callable[[], None]) -> bool:
        """Queue a callback to run when everything queued before it has been heard."""
        try:
            self._queue.put_nowait(_Cue(fire))
        except asyncio.QueueFull:
            return False
        return True

    def pause(self, utterance_id: str, seconds: float) -> bool:
        """Queue silence: what is said after it waits (a trick that needs the stage)."""
        try:
            self._queue.put_nowait(_Pause(utterance_id, seconds))
        except asyncio.QueueFull:
            return False
        return True

    def heard(self, utterance_id: str) -> list[str]:
        """What of an utterance has been heard by now (up to the pause, if paused),
        to the word: a chunk cut off halfway counts only its first words."""
        now = self._now()
        out = [p.words_by(now) for p in self._said if p.utterance_id == utterance_id]
        return [w for w in out if w]

    @property
    def busy(self) -> bool:
        return not self._queue.empty() or (self._current is not None and not self._current.done())

    @property
    def held(self) -> bool:
        return self._paused_at is not None

    def is_held(self) -> bool:  # a call, so type checkers don't carry an old answer
        return self._paused_at is not None

    @property
    def audible(self) -> bool:
        """Something is playing, or still to play from what was sent."""
        return self._play_end > self._now() or self.busy

    async def hold(self, playing: bool = False, ahead: bool = False) -> bool:
        """Hold the voice where it is. False if there was nothing to hold.
        `playing`: the page says the voice is audible (our own estimate may lag).
        `ahead`: hold while silent, so what is said next is synthesized and waits,
        ready to play the moment it is released."""
        if self._paused_at is not None or not (playing or ahead or self.audible):
            return False
        loop = asyncio.get_running_loop()
        self._paused_at = loop.time()
        for timer in list(self._timers):
            timer.cancel()
        with contextlib.suppress(AdapterClosedError):
            await self._call_adapter("pause_audio")
        return True

    async def release(self) -> None:
        """Carry on from where it was paused."""
        if self._paused_at is None:
            return
        loop = asyncio.get_running_loop()
        paused_at, shift = self._paused_at, loop.time() - self._paused_at
        self._paused_at = None
        for p in self._said:  # everything not yet heard now plays `shift` later
            if p.end > paused_at:
                p.start += shift
                p.end += shift
        self._play_end = self._play_end + shift if self._play_end > paused_at else 0.0
        held = list(self._timers.values())
        self._timers.clear()
        for fire, due in held:
            self._at(fire, due + shift)
        with contextlib.suppress(AdapterClosedError):
            await self._call_adapter("resume_audio")

    async def _call_adapter(self, name: str) -> None:
        method = getattr(self._adapter, name, None)  # optional: not every platform can
        if method is not None:
            await method()

    def _now(self) -> float:
        return self._paused_at if self._paused_at is not None else asyncio.get_running_loop().time()

    async def flush(self) -> None:
        """Stop talking now: drop queued text, cancel synthesis, silence the page."""
        while not self._queue.empty():
            self._queue.get_nowait()
        for timer in self._timers:
            timer.cancel()
        self._timers.clear()
        self._play_end = 0.0
        self._paused_at = None
        if self._current is not None and not self._current.done():
            self._current.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._current
        with contextlib.suppress(AdapterClosedError):
            await self._adapter.flush_audio()

    async def run(self) -> None:
        while True:
            item = await self._queue.get()
            if isinstance(item, _Cue):
                self._schedule(item.fire)
                continue
            if isinstance(item, _Pause):
                await self._silence(item)
                continue
            self._current = asyncio.create_task(self._speak(item))
            with contextlib.suppress(asyncio.CancelledError):
                await self._current
            self._current = None

    def _schedule(self, fire: Callable[[], None]) -> None:
        self._at(fire, max(self._play_end, self._now()))

    def _at(self, fire: Callable[[], None], due: float) -> None:
        """Run `fire` at loop time `due`; while paused it waits for the resume."""
        loop = asyncio.get_running_loop()

        def run() -> None:
            self._timers.pop(timer, None)
            fire()

        timer = loop.call_at(due, run)
        self._timers[timer] = (fire, due)
        if self._paused_at is not None:
            timer.cancel()  # kept in the dict; release() reschedules it

    async def _silence(self, item: _Pause) -> None:
        rate = self._tts.sample_rate
        pcm = bytes(int(item.seconds * rate) * 2)
        seq = self._seq.get(item.utterance_id, 0)
        self._seq[item.utterance_id] = seq + 1
        with contextlib.suppress(AdapterClosedError):
            await self._adapter.play_audio(PcmChunk(pcm, rate, item.utterance_id, seq, last=False))
        self._play_end = max(self._play_end, self._now()) + item.seconds

    async def _speak(self, item: _Say) -> None:
        played: _Played | None = None
        try:
            async for pcm in self._tts.stream(item.text, item.style):
                seq = self._seq.get(item.utterance_id, 0)
                self._seq[item.utterance_id] = seq + 1
                await self._adapter.play_audio(
                    PcmChunk(pcm, self._tts.sample_rate, item.utterance_id, seq, last=False)
                )
                now = self._now()
                seconds = len(pcm) / 2 / self._tts.sample_rate
                start = max(self._play_end, now)
                if played is None:  # this chunk starts playing when the audio before it ends
                    played = _Played(item.utterance_id, item.text, start, start)
                    self._said.append(played)
                self._play_end = start + seconds
                played.end = self._play_end
            if played is not None:
                played.complete = True
            self.chunks_spoken += 1
        except SynthesisError as exc:
            event(log, "speech synthesis failed", logging.WARNING, error=str(exc))
        except AdapterClosedError:
            pass
        if len(self._seq) > 64:  # bounded bookkeeping
            self._seq.clear()
