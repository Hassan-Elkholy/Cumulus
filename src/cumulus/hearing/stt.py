"""Speech-to-text behind a small protocol.

`HttpTranscriber` talks to any OpenAI-compatible `/audio/transcriptions`
endpoint, one utterance per request. It reuses one HTTP connection: from
outside the datacenter, a fresh TLS handshake alone costs more than the ASR.
"""

from __future__ import annotations

import io
import re
import wave
from dataclasses import dataclass
from typing import Protocol

import httpx
import numpy as np
from pydantic import SecretStr

from cumulus.audio.vad import RATE, Floats

_SPEAKER_PREFIX = re.compile(r"^\s*Speaker\s+\d+\s*:\s*", re.MULTILINE)
MAX_TEXT_CHARS = 2000


class TranscriptionError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class Transcription:
    text: str
    language: str | None = None


class Transcriber(Protocol):
    async def transcribe(self, audio: Floats, hints: str = "") -> Transcription:
        """Transcribe one utterance (float32, 16 kHz mono). `hints`: words likely to be
        said (names), for models that take a prompt; others ignore it."""
        ...


def to_wav(audio: Floats, rate: int = RATE) -> bytes:
    pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2").tobytes()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)
    return buf.getvalue()


class HttpTranscriber:
    def __init__(
        self,
        http: httpx.AsyncClient,
        base_url: str,
        model: str,
        api_key: SecretStr | None,
        language: str | None = None,
        timeout_s: float = 10.0,
        send_hints: bool = False,
    ) -> None:
        self._http = http
        self._url = base_url.rstrip("/") + "/audio/transcriptions"
        self._model = model
        self._language = language
        self._send_hints = send_hints  # only for models that use a prompt (Whisper)
        self._headers = {}
        if api_key is not None:
            self._headers["Authorization"] = f"Bearer {api_key.get_secret_value()}"
        self._timeout = httpx.Timeout(timeout_s, connect=min(5.0, timeout_s))

    async def transcribe(self, audio: Floats, hints: str = "") -> Transcription:
        data = {"model": self._model, "response_format": "verbose_json"}
        if self._language:
            data["language"] = self._language
        if self._send_hints and hints:
            data["prompt"] = hints[:400]
        try:
            resp = await self._http.post(
                self._url,
                headers=self._headers,
                files={"file": ("utterance.wav", to_wav(audio), "audio/wav")},
                data=data,
                timeout=self._timeout,
            )
        except httpx.HTTPError as exc:
            raise TranscriptionError(f"transcription request failed: {type(exc).__name__}") from exc
        if resp.status_code != httpx.codes.OK:
            raise TranscriptionError(f"transcription failed: HTTP {resp.status_code}")
        try:
            body = resp.json()
        except ValueError as exc:
            raise TranscriptionError("transcription response was not JSON") from exc
        return parse_transcription(body)


def parse_transcription(body: object) -> Transcription:
    """Accept plain OpenAI responses and diarizing servers ("Speaker 1: ...")."""
    if not isinstance(body, dict):
        raise TranscriptionError("unexpected transcription response")
    segments = body.get("segments")
    if isinstance(segments, list) and segments:
        parts = [str(s.get("text", "")).strip() for s in segments if isinstance(s, dict)]
        text = " ".join(p for p in parts if p)
    else:
        text = _SPEAKER_PREFIX.sub("", str(body.get("text", ""))).replace("\n", " ")
    text = " ".join(text.split())[:MAX_TEXT_CHARS]
    language = body.get("language")
    return Transcription(text=text, language=language if isinstance(language, str) else None)
