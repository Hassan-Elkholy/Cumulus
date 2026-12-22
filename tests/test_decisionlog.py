from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pytest

from cumulus.session.decisionlog import DecisionLog

DECISION = {"at": "2026-10-30T09:58:00+00:00", "respond": True, "rule": "name"}
WINDOW = [{"speaker": "Ana", "text": "Nova, any blockers?", "self": "False"}]


def only_log(directory: Path) -> Path:
    (path,) = directory.glob("*.jsonl")
    return path


async def test_evidence_level_never_writes_words(tmp_path: Path) -> None:
    dl = DecisionLog(tmp_path / "d", "evidence", retention_days=14)
    await dl.record("s1", DECISION, WINDOW)
    path = only_log(tmp_path / "d")
    entry = json.loads(path.read_text())
    assert entry["rule"] == "name"
    assert "window" not in entry
    assert "blockers" not in path.read_text()
    assert path.stat().st_mode & 0o077 == 0
    assert (tmp_path / "d").stat().st_mode & 0o077 == 0


async def test_full_level_includes_window(tmp_path: Path) -> None:
    dl = DecisionLog(tmp_path, "full", retention_days=14)
    await dl.record("s1", DECISION, WINDOW)
    await dl.record("s1", DECISION, WINDOW)
    path = only_log(tmp_path)
    lines = path.read_text().splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0])["window"][0]["text"] == "Nova, any blockers?"


async def test_audio_is_kept_only_at_full_level(tmp_path: Path) -> None:
    evidence = DecisionLog(tmp_path / "e", "evidence", retention_days=14)
    await evidence.record("s1", DECISION, WINDOW, b"RIFF....")
    assert list((tmp_path / "e").glob("*.wav")) == []
    full = DecisionLog(tmp_path / "f", "full", retention_days=14)
    await full.record("s1", DECISION, WINDOW, b"RIFF....")
    (wav,) = (tmp_path / "f").glob("*.wav")
    assert wav.read_bytes() == b"RIFF...."
    assert wav.stat().st_mode & 0o077 == 0
    assert json.loads(only_log(tmp_path / "f").read_text())["audio"] == wav.name


def test_retention_purges_old_files(tmp_path: Path) -> None:
    old = tmp_path / "20260101-s0.jsonl"
    old.write_text("{}\n")
    past = time.time() - 30 * 86_400
    os.utime(old, (past, past))
    fresh = tmp_path / "20261029-s1.jsonl"
    fresh.write_text("{}\n")
    DecisionLog(tmp_path, "evidence", retention_days=7)
    assert not old.exists()
    assert fresh.exists()


def test_off_is_not_a_log() -> None:
    with pytest.raises(ValueError, match="only when logging is enabled"):
        DecisionLog(Path("/nonexistent"), "off", retention_days=1)
