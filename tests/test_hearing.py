from __future__ import annotations

import io
import wave

import httpx
import numpy as np
import pytest
from pydantic import SecretStr

from cumulus.hearing.speakers import UNKNOWN, SpeakerResolver
from cumulus.hearing.stt import HttpTranscriber, TranscriptionError, parse_transcription, to_wav


def test_parse_diarized_and_plain_responses() -> None:
    assert parse_transcription({"text": "Speaker 1: Hello\nSpeaker 2: there"}).text == "Hello there"
    verbose = {
        "text": "Speaker 1: ignored",
        "language": "en",
        "segments": [
            {"speaker": 1, "text": " Hi Nova. "},
            {"speaker": 1, "text": "Are you there?"},
        ],
    }
    t = parse_transcription(verbose)
    assert (t.text, t.language) == ("Hi Nova. Are you there?", "en")
    with pytest.raises(TranscriptionError):
        parse_transcription(["not", "a", "dict"])


def test_wav_roundtrip() -> None:
    audio = np.sin(np.linspace(0, 100, 16000)).astype(np.float32) * 0.5
    with wave.open(io.BytesIO(to_wav(audio))) as w:
        assert (w.getframerate(), w.getnchannels(), w.getnframes()) == (16000, 1, 16000)


async def test_http_transcriber_sends_wav_and_reuses_client() -> None:
    seen: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return httpx.Response(200, json={"text": "Speaker 1: Good morning"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        stt = HttpTranscriber(http, "https://x/v1", "parakeet-ultra", SecretStr("k"))
        out = await stt.transcribe(np.zeros(1600, dtype=np.float32))
    assert out.text == "Good morning"
    assert seen[0].url.path == "/v1/audio/transcriptions"
    assert seen[0].headers["authorization"] == "Bearer k"
    assert b"parakeet-ultra" in seen[0].content
    assert b"RIFF" in seen[0].content


async def test_http_transcriber_errors_do_not_leak_details() -> None:
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda r: httpx.Response(500, text="secret stack trace"))
    ) as http:
        stt = HttpTranscriber(http, "https://x/v1", "m", None)
        with pytest.raises(TranscriptionError) as err:
            await stt.transcribe(np.zeros(160, dtype=np.float32))
    assert "secret" not in str(err.value)


def test_mapped_stream_wins() -> None:
    r = SpeakerResolver()
    a = r.resolve("s1", 0, 2, mapped="Ana")
    assert (a.speaker, a.source) == ("Ana", "stream")


def test_indicator_majority_then_learning() -> None:
    r = SpeakerResolver()
    r.participants(("Ana", "Sam"))
    # Ana marked speaking for most of the first utterance on stream s1
    r.indicator(0.0, ("Ana",))
    r.indicator(1.8, ())
    first = r.resolve("s1", 0.0, 2.0)
    assert (first.speaker, first.source) == ("Ana", "indicator")
    # Later utterance on s1 where the indicator is wrong (shows Sam): learning wins
    r.indicator(10.0, ("Ana",))
    r.indicator(12.0, ())
    r.resolve("s1", 10.0, 12.0)
    r.indicator(20.0, ("Sam",))
    r.indicator(22.0, ())
    late = r.resolve("s1", 20.0, 22.0)
    assert (late.speaker, late.source) == ("Ana", "learned")


def test_unknown_when_no_evidence() -> None:
    a = SpeakerResolver().resolve("s9", 0, 1)
    assert (a.speaker, a.confidence) == (UNKNOWN, 0.0)


async def test_hint_words_go_to_models_that_take_a_prompt() -> None:
    import httpx
    import numpy as np

    from cumulus.hearing.stt import HttpTranscriber

    seen: list[bytes] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.content)
        return httpx.Response(200, json={"text": "Hi Nova"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        audio = np.zeros(1600, dtype=np.float32)
        with_hints = HttpTranscriber(http, "http://x/v1", "w", None, send_hints=True)
        without = HttpTranscriber(http, "http://x/v1", "p", None)
        await with_hints.transcribe(audio, "Nova, Ana.")
        await without.transcribe(audio, "Nova, Ana.")
    assert b'name="prompt"' in seen[0]
    assert b"Nova, Ana." in seen[0]
    assert b'name="prompt"' not in seen[1]
