"""Untrusted page messages → adapter events. Shared by every page-based adapter
(the injected meeting bridge and the local client) so they cannot drift apart."""

from __future__ import annotations

import base64
import binascii

from cumulus.adapters.base import (
    AdapterError,
    AdapterEvent,
    AudioFrames,
    Playback,
    RenderStats,
    StreamEnded,
)
from cumulus.protocol import bridge


def to_event(msg: bridge.PageMessage, participant: str | None = None) -> AdapterEvent | None:
    """Map one validated page message; informational messages map to None."""
    match msg:
        case bridge.Audio(stream=stream, seq=seq, pcm=pcm):
            try:
                data = base64.b64decode(pcm, validate=True)
            except binascii.Error:
                return None
            if len(data) % 2:
                return None
            return AudioFrames(stream_id=stream, seq=seq, pcm=data, participant=participant)
        case bridge.Track(stream=stream, state="ended"):
            return StreamEnded(stream)
        case bridge.Playback(playing=playing):
            return Playback(playing)
        case bridge.Stats(fps=fps, frame_ms=frame_ms):
            return RenderStats(fps, frame_ms)
        case bridge.PageError(where=where, message=message):
            return AdapterError(where, message)
        case _:
            return None


def say_messages(
    pcm: bytes, rate: int, utterance_id: str, seq: int, last: bool, chunk_bytes: int
) -> list[dict[str, object]]:
    """Split one voice chunk into bridge-sized `say` messages."""
    out: list[dict[str, object]] = []
    for i in range(0, max(1, len(pcm)), chunk_bytes):
        part = pcm[i : i + chunk_bytes]
        out.append(
            {
                "t": "say",
                "id": utterance_id[:64],
                "seq": seq,
                "rate": rate,
                "pcm": base64.b64encode(part).decode("ascii"),
                "last": last and i + chunk_bytes >= len(pcm),
            }
        )
    return out
