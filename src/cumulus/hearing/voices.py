"""Voiceprints: recognise a voice the persona has heard before (opt-in).

A speaker-embedding model turns a few seconds of speech into a vector; the same
voice lands close to itself across meetings. Names come only from evidence the
meeting gives (one other person in the call, the platform's speaking indicator),
never from the vectors: a voice is enrolled under the name it already had, and
later lines in that voice get the name back. Still a label, not an identity
(SECURITY_MODEL): a match says "sounds like Ana", nothing more.

Voiceprints are biometric data. They are off unless configured, live in one local
file, and can be listed and forgotten through the control API.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import numpy.typing as npt

from cumulus.audio.vad import RATE, Floats

Vector = npt.NDArray[np.float32]
Embedder = Callable[[Floats], Vector]

MIN_EMBED_S = 1.0  # shorter clips give vectors too noisy to match on
MAX_EMBED_S = 20.0  # longer adds little and costs CPU
WEIGHT_CAP_S = 300.0  # an enrolled voice keeps adapting: old audio counts at most this much
FORMAT = 1


# -- features: Kaldi-style log mel filterbank, as the model was trained on --------------

_FRAME = 400  # 25 ms
_SHIFT = 160  # 10 ms
_FFT = 512
_MELS = 80


def _mel(f: npt.NDArray[np.float64] | float) -> npt.NDArray[np.float64]:
    return 1127.0 * np.log(1.0 + np.asarray(f, dtype=np.float64) / 700.0)


def _mel_banks() -> npt.NDArray[np.float32]:
    """Triangular filters equally spaced on the mel scale, 20 Hz to Nyquist (Kaldi)."""
    lo, hi = _mel(20.0), _mel(RATE / 2)
    delta = (hi - lo) / (_MELS + 1)
    bins = _mel(np.arange(_FFT // 2) * RATE / _FFT)
    banks = np.zeros((_MELS, _FFT // 2 + 1), dtype=np.float32)
    for i in range(_MELS):
        left, center, right = lo + i * delta, lo + (i + 1) * delta, lo + (i + 2) * delta
        up = (bins - left) / (center - left)
        down = (right - bins) / (right - center)
        banks[i, : _FFT // 2] = np.clip(np.minimum(up, down), 0.0, None)
    return banks


_BANKS = _mel_banks()
_WINDOW = np.hamming(_FRAME).astype(np.float32)


def fbank(audio: Floats) -> npt.NDArray[np.float32]:
    """(frames, 80) log mel energies with the mean removed per bin. Audio is 16 kHz."""
    x = np.asarray(audio, dtype=np.float32) * 32768.0  # the model saw 16-bit scale
    n = 1 + (len(x) - _FRAME) // _SHIFT
    if n < 1:
        return np.zeros((0, _MELS), dtype=np.float32)
    idx = np.arange(_FRAME)[None, :] + _SHIFT * np.arange(n)[:, None]
    frames = x[idx]
    frames = frames - frames.mean(axis=1, keepdims=True)  # DC offset
    frames = np.concatenate(  # pre-emphasis 0.97 (Kaldi: the first sample against itself)
        [frames[:, :1] * 0.03, frames[:, 1:] - 0.97 * frames[:, :-1]], axis=1
    )
    spec = np.abs(np.fft.rfft(frames * _WINDOW, n=_FFT)) ** 2
    feats = np.log(np.maximum(spec @ _BANKS.T, np.finfo(np.float32).eps))
    return (feats - feats.mean(axis=0, keepdims=True)).astype(np.float32)


class OnnxEmbedder:
    """A WeSpeaker-style ONNX model: (1, frames, 80) features → one vector."""

    def __init__(self, path: Path, threads: int = 1) -> None:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        self._session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        self._input = self._session.get_inputs()[0].name
        self.model_id = path.name

    def __call__(self, audio: Floats) -> Vector:
        feats = fbank(audio[: int(MAX_EMBED_S * RATE)])
        out = self._session.run(None, {self._input: feats[None, :, :]})[0]
        return unit(np.asarray(out, dtype=np.float32).reshape(-1))


def unit(v: Vector) -> Vector:
    norm = float(np.linalg.norm(v))
    return (v / norm).astype(np.float32) if norm > 0 else v.astype(np.float32)


# -- the store -------------------------------------------------------------------------


@dataclass(slots=True)
class _Voice:
    vector: Vector
    seconds: float
    updated: float


@dataclass(frozen=True, slots=True)
class Match:
    name: str
    score: float  # cosine similarity, -1..1


class VoiceBook:
    """Enrolled voices, by name, in one JSON file next to the meeting archive."""

    def __init__(
        self,
        path: Path,
        embed: Embedder,
        model_id: str,
        same_min: float = 0.55,
        margin: float = 0.05,
    ) -> None:
        self._path = path
        self.embed = embed
        self._model_id = model_id
        self._same_min = same_min
        self._margin = margin
        self._voices: dict[str, _Voice] = {}
        self._load()

    def _load(self) -> None:
        try:
            data = json.loads(self._path.read_text())
        except FileNotFoundError:
            return
        except (OSError, ValueError):
            return  # unreadable: start empty rather than fail the meeting
        # Vectors from another model are not comparable: ignore them.
        if data.get("format") != FORMAT or data.get("model") != self._model_id:
            return
        for name, v in data.get("voices", {}).items():
            vec = np.asarray(v.get("vector", []), dtype=np.float32)
            if vec.size and math.isfinite(float(v.get("seconds", 0))):
                self._voices[name] = _Voice(unit(vec), float(v["seconds"]), float(v["updated"]))

    def save(self) -> None:
        data = {
            "format": FORMAT,
            "model": self._model_id,
            "voices": {
                name: {
                    "vector": [round(float(x), 5) for x in v.vector],
                    "seconds": round(v.seconds, 1),
                    "updated": round(v.updated),
                }
                for name, v in self._voices.items()
            },
        }
        self._path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self._path.parent, prefix=".voices-")
        with os.fdopen(fd, "w") as f:
            json.dump(data, f)
        Path(tmp).chmod(0o600)  # biometric data: the owner only
        Path(tmp).replace(self._path)

    def match(self, vector: Vector) -> Match | None:
        """The enrolled voice this sounds like, if one clearly does."""
        scored = sorted(
            ((float(vector @ v.vector), name) for name, v in self._voices.items()), reverse=True
        )
        if not scored or scored[0][0] < self._same_min:
            return None
        if len(scored) > 1 and scored[0][0] - scored[1][0] < self._margin:
            return None  # two voices fit about as well: don't guess
        return Match(scored[0][1], scored[0][0])

    def enroll(self, name: str, vector: Vector, seconds: float) -> None:
        """Fold this audio's vector into the named voice (weighted by speech heard)."""
        old = self._voices.get(name)
        if old is None:
            self._voices[name] = _Voice(unit(vector), seconds, time.time())
            return
        w_old = min(old.seconds, WEIGHT_CAP_S)
        mixed = unit(old.vector * w_old + vector * seconds)
        self._voices[name] = _Voice(mixed, old.seconds + seconds, time.time())

    def voices(self) -> list[dict[str, object]]:
        return [
            {"name": name, "seconds": round(v.seconds), "updated": round(v.updated)}
            for name, v in sorted(self._voices.items())
        ]

    def forget(self, name: str) -> bool:
        if self._voices.pop(name, None) is None:
            return False
        self.save()
        return True


@dataclass(slots=True)
class VoiceTracker:
    """One meeting's view: what each named voice sounded like, enrolled at the end."""

    book: VoiceBook
    _heard: dict[str, list[tuple[Vector, float]]] = field(default_factory=dict)

    def observe(self, name: str, vector: Vector, seconds: float) -> None:
        """A line in a voice whose name the meeting vouched for."""
        self._heard.setdefault(name, []).append((vector, seconds))

    def finish(self) -> list[str]:
        """Enroll everything heard under a vouched name. Returns the names updated."""
        for name, parts in self._heard.items():
            secs = sum(s for _, s in parts)
            mean = unit(np.sum([v * s for v, s in parts], axis=0).astype(np.float32))
            self.book.enroll(name, mean, secs)
        names = list(self._heard)
        self._heard.clear()
        if names:
            self.book.save()
        return names
