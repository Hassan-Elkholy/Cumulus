from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from cumulus.audio.segmenter import UtteranceEnded
from cumulus.audio.vad import RATE
from cumulus.hearing.turns import N_SAMPLES, SmartTurn, TurnAssembler, log_mel, prepare

FIXTURE = Path(__file__).parent / "fixtures" / "whisper_logmel_ref.npy"
MODEL = Path("~/.local/share/cumulus/models/smart-turn/smart-turn-v3.2-cpu.onnx").expanduser()


def test_log_mel_matches_transformers_reference() -> None:
    """The fixture was produced by transformers.WhisperFeatureExtractor (see the module doc)."""
    n = 48000
    t = np.arange(n) / RATE
    noise = 0.05 * np.random.default_rng(1234).standard_normal(n)
    audio = (0.3 * np.sin(2 * np.pi * 220 * t) + noise).astype(np.float32)
    ours = log_mel(prepare(audio))
    assert ours.shape == (80, 800)
    ref = np.load(FIXTURE)
    assert float(np.max(np.abs(ours[:, ::25] - ref))) < 1e-5


def test_prepare_left_pads_and_keeps_the_end() -> None:
    short = prepare(np.ones(1000, dtype=np.float32))
    assert short.shape == (N_SAMPLES,)
    assert short[0] == short[1000], "zeros come first, the audio sits at the end"
    long = np.arange(N_SAMPLES + 500, dtype=np.float32)
    kept = prepare(long)
    assert kept.shape == (N_SAMPLES,)
    assert abs(float(kept.mean())) < 1e-3
    assert abs(float(kept.std()) - 1) < 1e-3


def utt(start: float, seconds: float, truncated: bool = False) -> UtteranceEnded:
    return UtteranceEnded(
        start, start + seconds, np.ones(int(seconds * RATE), np.float32), truncated
    )


class Scripted:
    def __init__(self, *probs: float | Exception) -> None:
        self.probs = list(probs)

    async def complete_probability(self, audio: object) -> float:
        p = self.probs.pop(0)
        if isinstance(p, Exception):
            raise p
        return p


async def test_complete_turn_passes_through() -> None:
    ta = TurnAssembler(Scripted(0.9))
    out = await ta.utterance("s", utt(0, 1), now=0)
    assert out is not None
    assert out.end_s == 1


async def test_unfinished_turn_is_held_and_merged_with_the_continuation() -> None:
    ta = TurnAssembler(Scripted(0.1, 0.95), hold_s=1.5)
    assert await ta.utterance("s", utt(0, 1), now=1.0) is None
    merged = await ta.utterance("s", utt(1.4, 1), now=2.0)
    assert merged is not None
    assert (merged.start_s, merged.end_s) == (0, 2.4)
    assert merged.audio.size == 2 * RATE
    assert ta.expired(now=10) == []


async def test_held_part_is_released_when_the_speaker_stays_quiet() -> None:
    ta = TurnAssembler(Scripted(0.1), hold_s=1.5)
    await ta.utterance("s", utt(0, 1), now=1.0)
    assert ta.expired(now=2.0) == []
    ((stream, part),) = ta.expired(now=2.6)
    assert (stream, part.end_s) == ("s", 1)


async def test_failures_and_truncation_never_stall_speech() -> None:
    ta = TurnAssembler(Scripted(RuntimeError("onnx")))
    assert await ta.utterance("s", utt(0, 1), now=0) is not None
    ta2 = TurnAssembler(Scripted())  # detector never called for a truncated turn
    assert await ta2.utterance("s", utt(0, 1, truncated=True), now=0) is not None


async def test_streams_are_independent_and_drop_releases() -> None:
    ta = TurnAssembler(Scripted(0.1, 0.1))
    await ta.utterance("a", utt(0, 1), now=0)
    await ta.utterance("b", utt(0, 1), now=0)
    held = ta.drop("a")
    assert held is not None
    assert [s for s, _ in ta.expired(now=99)] == ["b"]


@pytest.mark.skipif(not MODEL.exists(), reason="smart-turn model not fetched")
async def test_real_model_runs_and_is_a_probability() -> None:
    st = SmartTurn(MODEL, threads=2)
    p = await st.complete_probability(np.zeros(RATE, np.float32))
    assert 0.0 <= p <= 1.0
