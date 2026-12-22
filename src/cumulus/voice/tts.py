"""Text-to-speech behind a small protocol.

`HttpSynthesizer` streams raw PCM from an OpenAI-compatible `/audio/speech`
endpoint (`response_format: pcm`). `ToneSynthesizer` is a dependency-free
stand-in for tests and for exercising the pipeline before a voice is deployed.
"""

from __future__ import annotations

import math
import struct
from collections.abc import AsyncIterator
from typing import Protocol

import httpx
from pydantic import SecretStr

MAX_TTS_CHARS = 600
STREAM_CHUNK_BYTES = 4800  # 100 ms at 24 kHz PCM16


class SynthesisError(RuntimeError):
    pass


class Synthesizer(Protocol):
    @property
    def sample_rate(self) -> int: ...

    def stream(self, text: str, style: str | None = None) -> AsyncIterator[bytes]:
        """Mono PCM16 little-endian chunks at `sample_rate`, as soon as available."""
        ...


class HttpSynthesizer:
    def __init__(
        self,
        http: httpx.AsyncClient,
        base_url: str,
        model: str,
        voice: str,
        api_key: SecretStr | None,
        sample_rate: int = 24_000,
        timeout_s: float = 20.0,
        language: str | None = None,
    ) -> None:
        self._http = http
        self._language = language
        self._url = base_url.rstrip("/") + "/audio/speech"
        self._model = model
        self._voice = voice
        self._rate = sample_rate
        self._headers = {"Content-Type": "application/json"}
        if api_key is not None:
            self._headers["Authorization"] = f"Bearer {api_key.get_secret_value()}"
        self._timeout = httpx.Timeout(timeout_s, connect=min(5.0, timeout_s))

    @property
    def sample_rate(self) -> int:
        return self._rate

    async def stream(self, text: str, style: str | None = None) -> AsyncIterator[bytes]:
        body: dict[str, object] = {
            "model": self._model,
            "voice": self._voice,
            "input": text[:MAX_TTS_CHARS],
            "response_format": "pcm",
            "stream": True,
            "stream_format": "audio",  # raw PCM; the default for streams is SSE events
        }
        if style:
            body["instructions"] = style[:300]
        if self._language:
            body["language"] = self._language
        carry = b""
        try:
            async with self._http.stream(
                "POST", self._url, json=body, headers=self._headers, timeout=self._timeout
            ) as resp:
                if resp.status_code != httpx.codes.OK:
                    raise SynthesisError(f"speech synthesis failed: HTTP {resp.status_code}")
                ctype = resp.headers.get("content-type", "")
                if ctype.startswith(("text/", "application/")):  # played as PCM it is noise
                    raise SynthesisError(f"speech synthesis returned {ctype}, not audio")
                async for data in resp.aiter_bytes(STREAM_CHUNK_BYTES):
                    data = carry + data
                    whole = len(data) - (len(data) % 2)  # never split a sample
                    carry = data[whole:]
                    if whole:
                        yield data[:whole]
        except httpx.HTTPError as exc:
            raise SynthesisError(f"speech request failed: {type(exc).__name__}") from exc


class ToneSynthesizer:
    """Speaks in soft beeps, one per word. Handy before a real voice exists."""

    def __init__(self, sample_rate: int = 24_000) -> None:
        self._rate = sample_rate

    @property
    def sample_rate(self) -> int:
        return self._rate

    async def stream(self, text: str, style: str | None = None) -> AsyncIterator[bytes]:
        for i, _word in enumerate(text.split()):
            n = int(self._rate * 0.18)
            freq = 330 + 40 * (i % 4)
            yield struct.pack(
                f"<{n}h",
                *(
                    int(
                        9000
                        * math.sin(2 * math.pi * freq * k / self._rate)
                        * math.sin(math.pi * k / n)
                    )
                    for k in range(n)
                ),
            )
            yield b"\x00\x00" * int(self._rate * 0.05)
