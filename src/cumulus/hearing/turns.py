"""End of turn: has the speaker finished, or only paused? (pipecat smart-turn v3)

Smart Turn reads the last 8 s of raw audio (Whisper-tiny encoder + a small
head, int8 ONNX) and returns the probability that the turn is complete. A
mid-sentence pause ("Can you… check the logs?") then no longer ends the
turn early. It runs once per utterance end, off the event loop: ~110 ms on a
laptop CPU with 2 threads (the vendor quotes 12 ms on Apple silicon).

The Whisper log-mel front end is reimplemented in numpy (no `transformers`
dependency). `tests/test_turns.py` holds reference values from
`transformers.WhisperFeatureExtractor` so any drift fails loudly.
"""

from __future__ import annotations

import asyncio
from functools import cache
from pathlib import Path
from typing import Protocol

import numpy as np
import numpy.typing as npt

from cumulus.audio.segmenter import UtteranceEnded
from cumulus.audio.vad import RATE, Floats

WINDOW_S = 8
N_SAMPLES = WINDOW_S * RATE
N_FFT = 400
HOP = 160
N_MELS = 80


class TurnDetector(Protocol):
    async def complete_probability(self, audio: Floats) -> float:
        """Probability that the speaker finished their turn at the end of `audio`."""
        ...


def _hz_to_mel(hz: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Slaney mel scale: linear below 1 kHz, logarithmic above."""
    min_log_hz, min_log_mel, logstep = 1000.0, 15.0, np.log(6.4) / 27.0
    mel = 3.0 * hz / 200.0
    above = hz >= min_log_hz
    mel[above] = min_log_mel + np.log(hz[above] / min_log_hz) / logstep
    return mel


def _mel_to_hz(mel: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    min_log_hz, min_log_mel, logstep = 1000.0, 15.0, np.log(6.4) / 27.0
    hz = 200.0 * mel / 3.0
    above = mel >= min_log_mel
    hz[above] = min_log_hz * np.exp(logstep * (mel[above] - min_log_mel))
    return hz


@cache
def mel_filters() -> npt.NDArray[np.float64]:
    """(201, 80) Slaney-normalised triangular filters, as Whisper uses."""
    fft_freqs = np.linspace(0, RATE / 2, 1 + N_FFT // 2)
    mel_pts = np.linspace(
        _hz_to_mel(np.array([0.0]))[0], _hz_to_mel(np.array([8000.0]))[0], N_MELS + 2
    )
    hz_pts = _mel_to_hz(mel_pts)
    diff = np.diff(hz_pts)
    slopes = hz_pts[np.newaxis, :] - fft_freqs[:, np.newaxis]
    down = -slopes[:, :-2] / diff[:-1]
    up = slopes[:, 2:] / diff[1:]
    filters = np.maximum(0.0, np.minimum(down, up))
    enorm = 2.0 / (hz_pts[2 : N_MELS + 2] - hz_pts[:N_MELS])
    return np.asarray(filters * enorm[np.newaxis, :], dtype=np.float64)


@cache
def _hann() -> npt.NDArray[np.float64]:
    n = np.arange(N_FFT)
    return np.asarray(0.5 - 0.5 * np.cos(2 * np.pi * n / N_FFT), dtype=np.float64)  # periodic


def prepare(audio: Floats) -> npt.NDArray[np.float32]:
    """Keep the last 8 s (zero-padded at the start) and normalise, as smart-turn does."""
    x = np.asarray(audio, dtype=np.float32)[-N_SAMPLES:]
    if x.size < N_SAMPLES:
        x = np.concatenate([np.zeros(N_SAMPLES - x.size, dtype=np.float32), x])
    return np.asarray((x - x.mean()) / np.sqrt(x.var() + 1e-7), dtype=np.float32)


def log_mel(x: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    """Whisper log-mel spectrogram: (80, 800) for 8 s of 16 kHz audio."""
    padded = np.pad(x.astype(np.float64), N_FFT // 2, mode="reflect")
    n_frames = 1 + (padded.size - N_FFT) // HOP
    idx = np.arange(N_FFT)[np.newaxis, :] + HOP * np.arange(n_frames)[:, np.newaxis]
    frames = padded[idx] * _hann()
    power = np.abs(np.fft.rfft(frames, n=N_FFT, axis=1)) ** 2  # (frames, 201)
    mel = np.maximum(1e-10, power @ mel_filters())  # (frames, 80)
    spec = np.log10(mel).T[:, :-1]
    spec = np.maximum(spec, spec.max() - 8.0)
    return np.asarray((spec + 4.0) / 4.0, dtype=np.float32)


class SmartTurn:
    def __init__(self, model_path: Path, threads: int = 1) -> None:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(model_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )

    def _run(self, audio: Floats) -> float:
        features = log_mel(prepare(audio))[np.newaxis, ...]
        out = self._session.run(None, {"input_features": features})
        return float(out[0].reshape(-1)[0])

    async def complete_probability(self, audio: Floats) -> float:
        return await asyncio.to_thread(self._run, audio)


class TurnAssembler:
    """Joins utterances into turns: a pause the detector calls unfinished is held
    for up to `hold_s`, and if the same stream speaks again in that time the two
    parts become one turn. Detector failures count as "complete" (never stall)."""

    def __init__(
        self,
        detector: TurnDetector,
        hold_s: float = 1.0,
        threshold: float = 0.5,
        max_turn_s: float = 30.0,
    ) -> None:
        self._detector = detector
        self._hold_s = hold_s
        self._threshold = threshold
        self._max_samples = int(max_turn_s * RATE)
        self._pending: dict[str, tuple[UtteranceEnded, float]] = {}  # stream → (part, deadline)
        self._locks: dict[str, asyncio.Lock] = {}

    async def utterance(
        self, stream: str, utt: UtteranceEnded, now: float
    ) -> UtteranceEnded | None:
        """Feed a segmenter utterance; returns a finished turn, or None if held."""
        async with self._locks.setdefault(stream, asyncio.Lock()):
            held = self._pending.pop(stream, None)
            if held is not None:
                prev = held[0]
                audio = np.concatenate([prev.audio, utt.audio])[-self._max_samples :]
                utt = UtteranceEnded(
                    prev.start_s, utt.end_s, audio, prev.truncated or utt.truncated
                )
            if utt.truncated or utt.audio.size >= self._max_samples:
                return utt
            try:
                p = await self._detector.complete_probability(utt.audio)
            except Exception:
                return utt
            if p >= self._threshold:
                return utt
            self._pending[stream] = (utt, now + self._hold_s)
            return None

    def holding(self, stream: str) -> bool:
        return stream in self._pending

    def resumed(self, stream: str) -> None:
        """The speaker started talking again: keep holding until that part ends."""
        held = self._pending.get(stream)
        if held is not None:
            self._pending[stream] = (held[0], float("inf"))

    def expired(self, now: float) -> list[tuple[str, UtteranceEnded]]:
        """Held parts whose wait is over: they were the end of the turn after all."""
        done = [(s, u) for s, (u, deadline) in self._pending.items() if now >= deadline]
        for s, _ in done:
            del self._pending[s]
        return done

    def drop(self, stream: str) -> UtteranceEnded | None:
        """The stream ended: release whatever was held."""
        held = self._pending.pop(stream, None)
        self._locks.pop(stream, None)
        return held[0] if held else None
