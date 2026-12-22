"""Voice activity detection on 16 kHz mono PCM16, in 32 ms windows.

`SileroVad` (MIT, ONNX, CPU) is the default. `EnergyVad` is a dependency-free
fallback, used in tests and when the model has not been fetched yet.
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import numpy as np
import numpy.typing as npt

WINDOW = 512  # samples at 16 kHz = 32 ms (Silero's required window)
RATE = 16_000

Floats = npt.NDArray[np.float32]


class Vad(Protocol):
    def prob(self, window: Floats) -> float:
        """Speech probability for one WINDOW of float32 samples in [-1, 1]."""
        ...

    def reset(self) -> None: ...


class EnergyVad:
    """RMS threshold with a little hysteresis smoothing. Crude but predictable."""

    def __init__(self, threshold: float = 0.02) -> None:
        self._threshold = threshold
        self._smoothed = 0.0

    def prob(self, window: Floats) -> float:
        rms = float(np.sqrt(np.mean(np.square(window)))) if window.size else 0.0
        raw = min(1.0, rms / (2 * self._threshold))
        self._smoothed = 0.6 * self._smoothed + 0.4 * raw
        return self._smoothed

    def reset(self) -> None:
        self._smoothed = 0.0


class SileroVad:
    """Silero VAD v5+ ONNX. One instance per audio stream (it is stateful)."""

    def __init__(self, model_path: Path, threads: int = 1) -> None:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(model_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self._sr = np.array(RATE, dtype=np.int64)
        self._context_size = 64
        self.reset()

    def reset(self) -> None:
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, self._context_size), dtype=np.float32)

    def prob(self, window: Floats) -> float:
        if window.shape != (WINDOW,):
            raise ValueError(f"expected {WINDOW} samples, got {window.shape}")
        x = np.concatenate([self._context, window.reshape(1, -1)], axis=1)
        out, self._state = self._session.run(
            None, {"input": x, "state": self._state, "sr": self._sr}
        )
        self._context = x[:, -self._context_size :]
        return float(out[0][0])


def pcm16_to_float(pcm: bytes) -> Floats:
    return np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
