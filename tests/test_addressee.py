from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from cumulus.gate.addressee import PERSONA_ID, AddresseeScore, AudienceScorer, build_request
from cumulus.gate.policy import Gate
from cumulus.session.transcript import Line

T0 = datetime(2026, 10, 30, 9, 58, tzinfo=UTC)
MODEL_DIR = Path("~/.local/share/cumulus/models/audience").expanduser()


def line(text: str, speaker: str = "Sam", s: float = 0, is_self: bool = False) -> Line:
    return Line(T0 + timedelta(seconds=s), speaker, text, is_self)


class FixedScorer:
    def __init__(self, score: AddresseeScore | Exception) -> None:
        self.result = score

    async def score(
        self,
        line: Line,
        history: tuple[Line, ...],
        persona_name: str,
        persona_aliases: tuple[str, ...],
        participants: tuple[str, ...],
    ) -> AddresseeScore:
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


async def test_confident_individual_address_counts_even_at_eagerness_zero() -> None:
    gate = Gate(("nova",), None, addressee=FixedScorer(AddresseeScore(0.97, 0.05, 0.1)))
    d = await gate.decide(line("Could you open a ticket for that?"), (), "Nova", 0)
    assert d.respond
    assert d.evidence["rule"] == "addressee"


async def test_the_addressee_model_is_not_trusted_in_a_group() -> None:
    # In a call everyone talks into a microphone: it rated almost every line as
    # meant for the persona (2026-11-04 scrum).
    gate = Gate(("nova",), None, addressee=FixedScorer(AddresseeScore(0.99, 0.0, 0.1)))
    d = await gate.decide(line("Could you open a ticket for that?"), (), "Nova", 0, ("Sam", "Ana"))
    assert not d.respond


@pytest.mark.parametrize(
    "score",
    [
        AddresseeScore(0.97, 0.9, 0.0),  # said to the whole room: eagerness decides
        AddresseeScore(0.6, 0.0, 0.0),  # not confident
        AddresseeScore(0.95, 0.0, 0.8),  # model says unclear
    ],
)
async def test_weak_or_group_address_does_not_count(score: AddresseeScore) -> None:
    gate = Gate(("nova",), None, addressee=FixedScorer(score))
    d = await gate.decide(line("Anyone know the release date?"), (), "Nova", 0)
    assert not d.respond
    assert "p_to_persona" in d.evidence


async def test_scorer_failure_falls_through() -> None:
    gate = Gate(("nova",), None, addressee=FixedScorer(RuntimeError("onnx exploded")))
    d = await gate.decide(line("hello?"), (), "Nova", 0)
    assert not d.respond


def test_request_mapping_respects_model_limits() -> None:
    people = (*tuple(f"Person {i}" for i in range(12)), "Sam")
    history = (
        *tuple(line(f"line {i}", "Person 1", i) for i in range(10)),
        line("I can help", "Nova", 11, is_self=True),
    )
    req = build_request(line("Nova?"), history, "Nova", ("nova", "novah"), people, "assistant")
    ids = [c.id for c in req.present]
    assert ids[0] == PERSONA_ID
    assert len(ids) <= 8
    assert req.speaker not in ids, "the speaker is never among the people addressed"
    assert len(req.history) == 4
    assert req.history[-1].speaker == PERSONA_ID
    assert req.present[0].aliases == ["novah"]


def test_history_from_people_not_present_still_validates() -> None:
    # Someone who left, a speaker labeled differently from the participant list,
    # and a crowd past the 8-person cap: the request must still build.
    history = (line("bye all", "Bob", 1), line("hello?", "You", 2))
    req = build_request(line("and then?", "You", 3), history, "Nova", ("nova",), ("Sam",), "a")
    assert [h.text for h in req.history] == ["bye all", "hello?"]
    assert {h.speaker for h in req.history} <= {c.id for c in req.present} | {req.speaker}
    crowd = tuple(f"Person {i}" for i in range(12))
    late = (line("me too", "Latecomer", 1),)
    req = build_request(line("ok", "Person 0", 2), late, "Nova", ("nova",), crowd, "a")
    assert len(req.present) <= 8
    assert req.history == []


@pytest.mark.skipif(
    not (MODEL_DIR / "head_fp16.onnx").exists(), reason="audience model not fetched"
)
async def test_real_model_on_meeting_lines() -> None:
    scorer = AudienceScorer(MODEL_DIR, threads=2)
    people = ("Ana", "Sam")
    named = await scorer.score(
        line("Nova, are you there? Can you hear us?"), (), "Nova", ("novah",), people
    )
    other = await scorer.score(line("Ana, you go first."), (), "Nova", ("novah",), people)
    assert named.to_persona >= 0.9
    assert other.to_persona < 0.9, "a line to someone else must not pass the gate's bar"
