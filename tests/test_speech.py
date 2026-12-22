from __future__ import annotations

import asyncio

from cumulus.session.speech import SpeechOut
from cumulus.testing.fakes import FakeAdapter
from cumulus.voice.tts import ToneSynthesizer


async def test_cue_fires_when_the_audio_before_it_has_played() -> None:
    adapter = FakeAdapter()
    speech = SpeechOut(adapter, ToneSynthesizer(16_000))  # ~0.23 s of audio per word
    task = asyncio.create_task(speech.run())
    fired: list[float] = []
    loop = asyncio.get_running_loop()
    start = loop.time()
    speech.cue(lambda: fired.append(loop.time() - start))  # before any words: at once
    speech.say("u1", "one two", None)
    speech.cue(lambda: fired.append(loop.time() - start))  # after ~0.46 s of audio
    async with asyncio.timeout(3):
        while len(fired) < 2:  # noqa: ASYNC110 - polling a test observation
            await asyncio.sleep(0.01)
    assert fired[0] < 0.05
    assert 0.35 < fired[1] < 0.8
    task.cancel()


async def test_flush_cancels_pending_cues() -> None:
    speech = SpeechOut(FakeAdapter(), ToneSynthesizer(16_000))
    task = asyncio.create_task(speech.run())
    fired: list[int] = []
    speech.say("u1", "one two three four", None)
    speech.cue(lambda: fired.append(1))
    await asyncio.sleep(0.1)
    await speech.flush()
    await asyncio.sleep(1.2)
    assert fired == []
    task.cancel()


async def test_a_pause_holds_back_what_comes_after_it() -> None:
    adapter = FakeAdapter()
    speech = SpeechOut(adapter, ToneSynthesizer(16_000))
    task = asyncio.create_task(speech.run())
    loop = asyncio.get_running_loop()
    fired: list[float] = []
    start = loop.time()
    speech.pause("u1", 0.6)
    speech.cue(lambda: fired.append(loop.time() - start))
    async with asyncio.timeout(3):
        while not fired:  # noqa: ASYNC110 - polling a test observation
            await asyncio.sleep(0.01)
    assert 0.5 < fired[0] < 0.9
    assert adapter.played[0].pcm == bytes(int(0.6 * 16_000) * 2), "silence was sent"
    task.cancel()


async def test_heard_counts_words_up_to_the_moment_not_whole_sentences() -> None:
    speech = SpeechOut(FakeAdapter(), ToneSynthesizer(16_000))  # ~0.23 s per word
    task = asyncio.create_task(speech.run())
    speech.say("u1", "one two three four five six seven eight", None)
    await asyncio.sleep(0.6)
    heard = " ".join(speech.heard("u1")).split()
    assert 1 <= len(heard) <= 4, heard
    assert heard == ["one", "two", "three", "four"][: len(heard)]
    await asyncio.sleep(2.0)
    assert " ".join(speech.heard("u1")) == "one two three four five six seven eight"
    task.cancel()


async def test_hold_stops_the_clock_and_release_carries_on() -> None:
    adapter = FakeAdapter()
    speech = SpeechOut(adapter, ToneSynthesizer(16_000))
    task = asyncio.create_task(speech.run())
    loop = asyncio.get_running_loop()
    fired: list[float] = []
    start = loop.time()
    speech.say("u1", "one two three four", None)  # ~0.9 s
    speech.cue(lambda: fired.append(loop.time() - start))
    await asyncio.sleep(0.3)
    assert await speech.hold()
    assert speech.held
    assert adapter.pauses == 1
    words = speech.heard("u1")
    await asyncio.sleep(1.0)
    assert speech.heard("u1") == words, "nothing more is heard while held"
    assert fired == [], "the cue waits for the words before it"
    await speech.release()
    assert adapter.resumes == 1
    assert not speech.held
    async with asyncio.timeout(3):
        while not fired:  # noqa: ASYNC110 - polling a test observation
            await asyncio.sleep(0.01)
    assert 1.4 < fired[0] < 2.2, "the cue fires after the held second"
    task.cancel()


async def test_nothing_to_hold_when_silent() -> None:
    speech = SpeechOut(FakeAdapter(), ToneSynthesizer(16_000))
    assert not await speech.hold()
