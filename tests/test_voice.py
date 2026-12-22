from __future__ import annotations

import json

import httpx
import pytest
from pydantic import SecretStr

from cumulus.voice.chunker import SentenceChunker
from cumulus.voice.tts import HttpSynthesizer, SynthesisError, ToneSynthesizer


def chunks_of(text: str, step: int = 3, **kw: int) -> list[str]:
    c = SentenceChunker(**kw)
    out: list[str] = []
    for i in range(0, len(text), step):
        out += c.feed(text[i : i + step])
    return out + c.flush()


def test_sentences_split_and_join_back() -> None:
    text = "Morning everyone! I can hear you fine. Shall I start?"
    got = chunks_of(text)
    assert got == ["Morning everyone!", "I can hear you fine.", "Shall I start?"]


def test_first_chunk_may_break_at_a_clause() -> None:
    got = chunks_of(
        "Yes, I looked at the logs earlier today, and the timeout comes from the proxy."
    )
    assert got[0] == "Yes, I looked at the logs earlier today,"
    assert " ".join(got).replace("  ", " ") == (
        "Yes, I looked at the logs earlier today, and the timeout comes from the proxy."
    )


def test_abbreviations_do_not_split() -> None:
    got = chunks_of(
        "We could use a proxy, e.g. nginx or envoy. Dr. Smith agrees.", first_clause_min=200
    )
    assert got == ["We could use a proxy, e.g. nginx or envoy.", "Dr. Smith agrees."]


def test_long_runs_are_capped() -> None:
    got = chunks_of("word " * 100, max_chars=60)
    assert all(len(c) <= 60 for c in got)
    assert sum(len(c.split()) for c in got) == 100


async def test_http_synthesizer_streams_whole_samples() -> None:
    seen: dict[str, object] = {}

    def handler(req: httpx.Request) -> httpx.Response:
        seen.update(json.loads(req.content))
        return httpx.Response(
            200, content=b"\x01\x00\x02\x00\x03", headers={"content-type": "audio/pcm"}
        )  # odd byte count

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        tts = HttpSynthesizer(http, "https://t/v1", "voxcpm2", "nova", SecretStr("k"))
        pcm = b"".join([c async for c in tts.stream("Hi there.", style="cheerful")])
    assert len(pcm) % 2 == 0
    assert seen["response_format"] == "pcm"
    assert seen["instructions"] == "cheerful"
    assert seen["voice"] == "nova"
    assert seen["stream_format"] == "audio"


async def test_http_synthesizer_rejects_non_audio() -> None:
    sse = b'event: speech.audio.delta\ndata: {"audio": "AAAA"}\n\n'
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda r: httpx.Response(
                200, content=sse, headers={"content-type": "text/event-stream"}
            )
        )
    ) as http:
        tts = HttpSynthesizer(http, "https://t/v1", "m", "v", None)
        with pytest.raises(SynthesisError, match="not audio"):
            _ = [c async for c in tts.stream("x")]


async def test_http_synthesizer_error() -> None:
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda r: httpx.Response(503))
    ) as http:
        tts = HttpSynthesizer(http, "https://t/v1", "m", "v", None)
        with pytest.raises(SynthesisError):
            _ = [c async for c in tts.stream("x")]


async def test_tone_synthesizer_length_tracks_words() -> None:
    tts = ToneSynthesizer(16_000)
    short = b"".join([c async for c in tts.stream("hi")])
    long = b"".join([c async for c in tts.stream("hi there how are you")])
    assert len(long) > 4 * len(short) * 0.9
