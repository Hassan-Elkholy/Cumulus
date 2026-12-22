from __future__ import annotations

import numpy as np
import pytest

from cumulus.audio.segmenter import Segmenter, SegmenterConfig, SpeechStarted, UtteranceEnded
from cumulus.audio.vad import RATE, EnergyVad


def pcm(seconds: float, amp: float = 0.0, freq: float = 200.0) -> bytes:
    t = np.arange(int(seconds * RATE)) / RATE
    x = amp * np.sin(2 * np.pi * freq * t)
    return (x * 32767).astype("<i2").tobytes()


def feed_in_frames(seg: Segmenter, data: bytes, frame_ms: int = 100) -> list[object]:
    step = RATE * 2 * frame_ms // 1000
    out: list[object] = []
    for i in range(0, len(data), step):
        out += seg.feed(data[i : i + step])
    return out


def test_one_utterance_with_preroll() -> None:
    seg = Segmenter(EnergyVad())
    events = feed_in_frames(seg, pcm(1.0) + pcm(1.2, amp=0.3) + pcm(1.0))
    starts = [e for e in events if isinstance(e, SpeechStarted)]
    ends = [e for e in events if isinstance(e, UtteranceEnded)]
    assert len(starts) == 1
    assert len(ends) == 1
    utt = ends[0]
    assert 0.7 < utt.start_s < 1.05, "pre-roll reaches slightly before the onset"
    assert 1.2 <= utt.end_s - utt.start_s <= 1.7
    assert not utt.truncated
    assert not seg.speaking


def test_short_pause_does_not_split() -> None:
    seg = Segmenter(EnergyVad(), SegmenterConfig(end_silence_ms=600))
    data = pcm(0.5) + pcm(0.6, amp=0.3) + pcm(0.3) + pcm(0.6, amp=0.3) + pcm(1.0)
    ends = [e for e in feed_in_frames(seg, data) if isinstance(e, UtteranceEnded)]
    assert len(ends) == 1


def test_long_speech_is_truncated() -> None:
    seg = Segmenter(EnergyVad(), SegmenterConfig(max_utterance_s=2.0))
    ends = [e for e in feed_in_frames(seg, pcm(5.0, amp=0.3)) if isinstance(e, UtteranceEnded)]
    assert ends
    assert ends[0].truncated
    assert ends[0].end_s - ends[0].start_s <= 2.1


def test_click_is_dropped() -> None:
    seg = Segmenter(EnergyVad(), SegmenterConfig(min_voiced_ms=200))
    events = feed_in_frames(seg, pcm(0.5) + pcm(0.12, amp=0.5) + pcm(1.0))
    assert not [e for e in events if isinstance(e, UtteranceEnded)]


def test_flush_ends_open_utterance() -> None:
    seg = Segmenter(EnergyVad())
    feed_in_frames(seg, pcm(0.2) + pcm(1.0, amp=0.3))
    assert seg.speaking
    (ended,) = seg.flush()
    assert isinstance(ended, UtteranceEnded)
    assert seg.flush() == []


@pytest.mark.parametrize("frame_ms", [10, 20, 100, 250])
def test_frame_size_does_not_matter(frame_ms: int) -> None:
    data = pcm(0.5) + pcm(1.0, amp=0.3) + pcm(1.0)
    ends = [
        e
        for e in feed_in_frames(Segmenter(EnergyVad()), data, frame_ms)
        if isinstance(e, UtteranceEnded)
    ]
    assert len(ends) == 1
