"""Voiceprints: features, the store, and matching."""

from __future__ import annotations

import stat
from pathlib import Path

import numpy as np

from cumulus.audio.vad import RATE
from cumulus.hearing.speakers import SpeakerResolver
from cumulus.hearing.voices import VoiceBook, VoiceTracker, fbank, unit


def vec(*xs: float) -> np.ndarray:
    return unit(np.asarray(xs, dtype=np.float32))


def book(path: Path, model: str = "m1") -> VoiceBook:
    return VoiceBook(path, lambda _a: vec(1, 0, 0), model)


def test_fbank_is_80_bins_every_10_ms_with_the_mean_removed() -> None:
    rng = np.random.default_rng(0)
    audio = (rng.standard_normal(RATE) * 0.1).astype(np.float32)
    feats = fbank(audio)
    assert feats.shape == (98, 80)
    assert np.isfinite(feats).all()
    assert np.allclose(feats.mean(axis=0), 0, atol=1e-3)


def test_too_short_audio_gives_no_frames() -> None:
    assert fbank(np.zeros(100, dtype=np.float32)).shape == (0, 80)


def test_a_clear_match_names_the_voice(tmp_path: Path) -> None:
    b = book(tmp_path / "v.json")
    b.enroll("Ana", vec(1, 0, 0), 30)
    b.enroll("Bob", vec(0, 1, 0), 30)
    found = b.match(vec(0.9, 0.1, 0))
    assert found is not None
    assert found.name == "Ana"
    assert b.match(vec(0, 0, 1)) is None  # nobody we know


def test_two_voices_that_fit_equally_well_give_no_name(tmp_path: Path) -> None:
    b = book(tmp_path / "v.json")
    b.enroll("Ana", vec(1, 0, 0), 30)
    b.enroll("Bob", vec(0.99, 0.14, 0), 30)
    assert b.match(vec(1, 0.07, 0)) is None


def test_voices_survive_a_restart_and_are_owner_only(tmp_path: Path) -> None:
    path = tmp_path / "v.json"
    b = book(path)
    b.enroll("Ana", vec(1, 0, 0), 12)
    b.save()
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    again = book(path)
    assert [v["name"] for v in again.voices()] == ["Ana"]
    assert book(path, model="other").voices() == []  # another model's vectors don't compare


def test_forgetting_a_voice_removes_it_from_disk(tmp_path: Path) -> None:
    path = tmp_path / "v.json"
    b = book(path)
    b.enroll("Ana", vec(1, 0, 0), 12)
    b.save()
    assert b.forget("Ana")
    assert not b.forget("Ana")
    assert book(path).voices() == []


def test_a_meeting_enrolls_the_named_voices_it_heard(tmp_path: Path) -> None:
    b = book(tmp_path / "v.json")
    tracker = VoiceTracker(b)
    tracker.observe("Ana", vec(1, 0.2, 0), 4)
    tracker.observe("Ana", vec(1, -0.2, 0), 4)
    assert tracker.finish() == ["Ana"]
    found = b.match(vec(1, 0, 0))
    assert found is not None
    assert found.score > 0.99
    assert tracker.finish() == []  # nothing twice


def test_enrolling_again_keeps_adapting(tmp_path: Path) -> None:
    b = book(tmp_path / "v.json")
    b.enroll("Ana", vec(1, 0, 0), 10)
    b.enroll("Ana", vec(0, 1, 0), 10)
    assert b.voices()[0]["seconds"] == 20
    found = b.match(vec(1, 1, 0))
    assert found is not None
    assert found.score > 0.99


def test_one_other_person_in_the_call_is_who_spoke() -> None:
    r = SpeakerResolver()
    r.participants(("Ana",))
    who = r.resolve("s1", 0.0, 1.0)
    assert (who.speaker, who.source) == ("Ana", "roster")
    r.participants(("Ana", "Bob"))
    assert r.resolve("s1", 2.0, 3.0).speaker == "Someone"
