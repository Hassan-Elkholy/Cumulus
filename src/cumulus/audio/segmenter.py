"""Cuts one audio stream into utterances using a VAD.

Feed arbitrary-length PCM16 frames; get `SpeechStarted` when someone starts
talking and `UtteranceEnded` (with the audio, including a short pre-roll) when
they pause long enough. Time is measured in samples, so it is deterministic.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from cumulus.audio.vad import RATE, WINDOW, Floats, Vad, pcm16_to_float


@dataclass(frozen=True, slots=True)
class SegmenterConfig:
    start_threshold: float = 0.5
    end_threshold: float = 0.35
    start_windows: int = 2  # consecutive speech windows to start (64 ms)
    end_silence_ms: int = 600  # silence that ends an utterance
    pre_roll_ms: int = 250
    max_utterance_s: float = 25.0
    min_voiced_ms: int = 200  # utterances with less actual speech (clicks, coughs) are dropped


@dataclass(frozen=True, slots=True)
class SpeechStarted:
    at_s: float  # stream time


@dataclass(frozen=True, slots=True)
class UtteranceEnded:
    start_s: float
    end_s: float
    audio: Floats  # float32, 16 kHz
    truncated: bool  # hit max_utterance_s


SegmentEvent = SpeechStarted | UtteranceEnded


class Segmenter:
    def __init__(self, vad: Vad, config: SegmenterConfig | None = None) -> None:
        self._vad = vad
        self._cfg = config or SegmenterConfig()
        self._pending = np.zeros(0, dtype=np.float32)
        self._samples = 0  # samples consumed (stream clock)
        pre = int(self._cfg.pre_roll_ms * RATE / 1000 / WINDOW) + 1
        self._preroll: deque[Floats] = deque(maxlen=pre)
        self._speech: list[Floats] = []
        self._in_speech = False
        self._start_run = 0
        self._silence = 0
        self._voiced = 0  # windows above end_threshold in the current utterance
        self._start_sample = 0

    @property
    def speaking(self) -> bool:
        return self._in_speech

    @property
    def voiced_s(self) -> float:
        """Seconds of actual speech in the utterance in progress (0 when silent)."""
        return self._voiced * WINDOW / RATE if self._in_speech else 0.0

    def feed(self, pcm: bytes) -> list[SegmentEvent]:
        self._pending = np.concatenate([self._pending, pcm16_to_float(pcm)])
        events: list[SegmentEvent] = []
        end_windows = max(1, int(self._cfg.end_silence_ms * RATE / 1000 / WINDOW))
        max_windows = int(self._cfg.max_utterance_s * RATE / WINDOW)
        while self._pending.size >= WINDOW:
            window, self._pending = self._pending[:WINDOW], self._pending[WINDOW:]
            p = self._vad.prob(window)
            self._samples += WINDOW
            if not self._in_speech:
                self._preroll.append(window)
                self._start_run = self._start_run + 1 if p >= self._cfg.start_threshold else 0
                if self._start_run >= self._cfg.start_windows:
                    self._in_speech = True
                    self._speech = list(self._preroll)
                    self._start_sample = self._samples - WINDOW * len(self._speech)
                    self._silence = 0
                    self._voiced = self._start_run
                    events.append(SpeechStarted(self._start_sample / RATE))
                continue
            self._speech.append(window)
            if p < self._cfg.end_threshold:
                self._silence += 1
            else:
                self._silence = 0
                self._voiced += 1
            truncated = len(self._speech) >= max_windows
            if self._silence >= end_windows or truncated:
                ended = self._finish(truncated)
                if ended is not None:
                    events.append(ended)
        return events

    def flush(self) -> list[SegmentEvent]:
        """End any utterance in progress (e.g. the stream ended)."""
        if not self._in_speech:
            return []
        ended = self._finish(truncated=False)
        return [ended] if ended is not None else []

    def _finish(self, truncated: bool) -> UtteranceEnded | None:
        # Trim trailing silence but keep ~150 ms of it, which end-of-turn models like.
        keep_tail = max(0, self._silence - int(0.15 * RATE / WINDOW))
        windows = self._speech[: len(self._speech) - keep_tail] if keep_tail else self._speech
        audio = np.concatenate(windows) if windows else np.zeros(0, dtype=np.float32)
        start = self._start_sample / RATE
        end = start + audio.size / RATE
        self._in_speech = False
        self._speech = []
        self._start_run = 0
        self._silence = 0
        self._preroll.clear()
        self._vad.reset()
        voiced_ms = self._voiced * WINDOW * 1000 / RATE
        self._voiced = 0
        if voiced_ms < self._cfg.min_voiced_ms:
            return None
        return UtteranceEnded(start, end, audio, truncated)
