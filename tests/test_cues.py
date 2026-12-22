from __future__ import annotations

from cumulus.voice.cues import Cue, CueParser, speakable, strip_cues


def run(*deltas: str) -> list[str | Cue]:
    p = CueParser()
    out: list[str | Cue] = []
    for d in deltas:
        out.extend(p.feed(d))
    p.flush()
    return out


def test_cues_split_the_words() -> None:
    assert run("{twirl} Ta-da! Now {sparkle}{rainbow} done.") == [
        Cue("twirl"),
        " Ta-da! Now ",
        Cue("sparkle"),
        Cue("rainbow"),
        " done.",
    ]


def test_cue_split_across_deltas() -> None:
    assert run("Watch {tw", "ir", "l} wow") == ["Watch ", Cue("twirl"), " wow"]


def test_braces_never_reach_the_voice() -> None:
    # Not a cue after MAX_CUE_CHARS: the opening part is dropped, the rest is spoken.
    long = "{" + "x" * 40 + "} after"
    assert run(long) == ["x" * 16 + " after"]
    spoken = "".join(p for p in run("a } b {unclosed") if isinstance(p, str))
    assert "{" not in spoken
    assert "}" not in spoken
    assert spoken == "a  b "


def test_strip_cues() -> None:
    assert strip_cues("{nod} Sure, {happy} on it.") == "Sure, on it."


def test_speakable_drops_emoji_and_markdown_but_keeps_words() -> None:
    assert speakable("Warming up the cloud ☁️ **now** 👍🏽!") == "Warming up the cloud  now !"
    assert speakable("Café, naïve, مرحبا, 30% — ok?") == "Café, naïve, مرحبا, 30% — ok?"
