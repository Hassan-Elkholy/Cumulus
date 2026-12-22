"""Opt-in log of gate decisions: the data for calibrating thresholds and,
later, fine-tuning a decision model (ADR-0007).

Levels (`diagnostics.decision_log`):
- "off" (default): nothing is written.
- "evidence": scores, rule, outcome and timing only, never the words.
- "full": also the transcript window that was judged and the utterance audio
  (a WAV per line, for checking speech recognition). This is meeting content:
  sensitive, kept only for `retention_days` (CONVENTIONS §3.9).
Files are JSON lines, one per session per day, owner-only, size-capped.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from cumulus.core.log import event

log = logging.getLogger(__name__)

MAX_FILE_BYTES = 20 * 1024 * 1024
Level = Literal["off", "evidence", "full"]


class DecisionLog:
    def __init__(self, directory: Path, level: Level, retention_days: int) -> None:
        if level == "off":
            raise ValueError("construct a DecisionLog only when logging is enabled")
        self._dir = directory
        self.level = level
        self._retention_s = retention_days * 86_400
        self._dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.purge()

    def purge(self) -> int:
        """Delete files older than the retention period. Returns how many were removed."""
        cutoff = time.time() - self._retention_s
        removed = 0
        for path in (*self._dir.glob("*.jsonl"), *self._dir.glob("*.wav")):
            if path.stat().st_mtime < cutoff:
                path.unlink(missing_ok=True)
                removed += 1
        if removed:
            event(log, "purged old decision logs", removed=removed)
        return removed

    async def record(
        self,
        session_id: str,
        decision: dict[str, Any],
        window: list[dict[str, str]],
        audio_wav: bytes | None = None,
    ) -> None:
        entry = {"session": session_id, **decision}
        if self.level == "full":
            entry["window"] = window
        else:
            audio_wav = None
        await asyncio.to_thread(self._append, session_id, entry, audio_wav)

    async def timing(self, session_id: str, entry: dict[str, Any]) -> None:
        """One timing event for the turn-taking study (no words, any level): who spoke
        when, when the persona spoke, and how its turns went. See scripts/turn_report.py."""
        await asyncio.to_thread(self._append, session_id, entry, None, ".timing")

    def _append(
        self,
        session_id: str,
        entry: dict[str, Any],
        audio_wav: bytes | None,
        kind: str = "",
    ) -> None:
        day = datetime.now(UTC).strftime("%Y%m%d")
        stem = f"{day}-{session_id}"
        path = self._dir / f"{stem}{kind}.jsonl"
        if path.exists() and path.stat().st_size > MAX_FILE_BYTES:
            return
        if audio_wav is not None:
            name = f"{stem}-{time.time_ns()}.wav"
            fd = os.open(self._dir / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "wb") as fh:
                fh.write(audio_wav)
            entry["audio"] = name
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        with os.fdopen(fd, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
