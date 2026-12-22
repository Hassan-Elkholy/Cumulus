from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pytest

from cumulus.gate.decider import (
    Answer,
    Choice,
    DecisionError,
    Question,
    SystemOneDecider,
    YesNo,
    build_request,
    parse_answers,
)
from cumulus.gate.policy import Gate, threshold
from cumulus.session.transcript import Line

T0 = datetime(2026, 10, 30, 9, 58, tzinfo=UTC)


class FixedDecider:
    def __init__(self, p: float | Exception) -> None:
        self.p = p
        self.calls: list[dict[str, Any]] = []

    async def decide(
        self, state: dict[str, Any], questions: dict[str, Question]
    ) -> dict[str, Answer]:
        self.calls.append(state)
        if isinstance(self.p, Exception):
            raise self.p
        return {"reply": Answer(probability=self.p)}


def line(text: str, speaker: str = "Ana", s: float = 0, is_self: bool = False) -> Line:
    return Line(T0 + timedelta(seconds=s), speaker, text, is_self)


@pytest.mark.parametrize(
    ("text", "named"),
    [
        ("Nova, are you there?", True),
        ("hey nova!", True),
        ("Novah can you check", True),
        ("the nova was bright today", True),  # accepted false positive; the brain may stay_silent
        ("novaline deploy failed", False),
        ("nova-like numbers", False),
        ("Ana, your turn", False),
    ],
)
def test_name_rule(text: str, named: bool) -> None:
    assert Gate(("nova", "novah"), None).named(text) is named


def test_threshold_curve() -> None:
    assert threshold(0) is None
    values = [threshold(e) for e in range(1, 11)]
    assert all(v is not None for v in values)
    assert values == sorted(values, reverse=True), "more eager, lower bar"
    assert threshold(100) == threshold(10)


async def test_followup_rule() -> None:
    gate = Gate(("nova",), None)
    hist = (line("Should I look into that?", "Nova", 0, is_self=True),)
    d = await gate.decide(line("Yes please!", s=5), hist, "Nova", eagerness=0)
    assert d.respond
    assert d.evidence["rule"] == "followup"
    late = await gate.decide(line("Anyway, next topic", s=60), hist, "Nova", eagerness=0)
    assert not late.respond
    # A statement isn't waiting for an answer: "Sweet." after it is for the room.
    said = (line("Correction: it's one endpoint.", "Nova", 0, is_self=True),)
    ack = await gate.decide(line("Sweet.", s=3), said, "Nova", eagerness=0)
    assert not ack.respond


async def test_a_line_to_someone_else_is_not_a_followup() -> None:
    gate = Gate(("nova",), None)
    hist = (line("Morning everyone, how are you?", "Nova", 0, is_self=True),)
    people = ("Ana", "Bob Smith", "Nova")
    to_bob = await gate.decide(line("Bob, why does login time out?", s=3), hist, "Nova", 0, people)
    assert not to_bob.respond
    reply = await gate.decide(line("Morning to you too!", s=3), hist, "Nova", 0, people)
    assert reply.evidence["rule"] == "followup"


async def test_a_mention_is_not_an_address() -> None:
    gate = Gate(("nova",), None)
    people = ("Ana", "Bob", "Nova")
    for text in (
        "And also I handled the issue reported by Nova yesterday and it looks good to me.",
        "So the thing that Nova found in the pipeline was a timeout in the cleanup job.",
        "I think Nova's merge request is fine.",
    ):
        d = await gate.decide(line(text), (), "Nova", 0, people)
        assert not d.respond, text
        assert d.evidence["rule"] == "mention"
    for text in ("Nova, do you have anything to add?", "What do you think, Nova?", "Thanks Nova"):
        d = await gate.decide(line(text), (), "Nova", 0, people)
        assert d.evidence["rule"] == "name", text


async def test_one_on_one_rule() -> None:
    gate = Gate(("nova",), None)
    alone = await gate.decide(line("What time is it?"), (), "Nova", 0, ("Ana", "Nova"))
    assert alone.respond
    assert alone.evidence["rule"] == "one_on_one"
    crowd = await gate.decide(line("What time is it?"), (), "Nova", 0, ("Ana", "Sam"))
    assert not crowd.respond
    # The platform can't always say who spoke; headcount decides.
    unlabeled = await gate.decide(
        line("What time is it?", "Someone"), (), "Nova", 0, ("Sam", "Nova")
    )
    assert unlabeled.evidence["rule"] == "one_on_one"


async def test_decider_against_eagerness() -> None:
    dec = FixedDecider(0.6)
    gate = Gate(("nova",), dec)
    quiet = await gate.decide(line("Does anyone know the release date?"), (), "Nova", eagerness=2)
    chatty = await gate.decide(line("Does anyone know the release date?"), (), "Nova", eagerness=8)
    assert not quiet.respond
    assert chatty.respond
    assert quiet.evidence["p_reply"] == 0.6
    assert dec.calls[0]["assistant"] == "Nova"


async def test_eagerness_zero_never_calls_decider() -> None:
    dec = FixedDecider(0.99)
    d = await Gate(("nova",), dec).decide(line("anyone?"), (), "Nova", eagerness=0)
    assert not d.respond
    assert dec.calls == []


async def test_decider_failure_means_silence() -> None:
    gate = Gate(("nova",), FixedDecider(DecisionError("down")))
    d = await gate.decide(line("anyone?"), (), "Nova", eagerness=10)
    assert not d.respond
    assert d.evidence["rule"] == "error"


def test_systemone_request_and_response_shapes() -> None:
    qs: dict[str, Question] = {
        "reply": YesNo("Reply now?"),
        "mood": Choice("Which mood?", {"happy": "Happy", "sad": "Sad"}),
    }
    req = build_request({"x": 1}, qs)
    assert req["questions"]["reply"]["type"] == "noul"
    assert req["questions"]["mood"]["criteria"] == {"happy": "Happy", "sad": "Sad"}
    ans = parse_answers(
        {
            "answers": {
                "reply": {"type": "noul", "noul": 0.81},
                "mood": {
                    "type": "choice",
                    "choice": "happy",
                    "probabilities": {"happy": 0.9, "sad": 0.1},
                },
            }
        },
        qs,
    )
    assert ans["reply"].probability == 0.81
    assert ans["mood"].choice == "happy"
    with pytest.raises(DecisionError):
        parse_answers({"answers": {"reply": {"noul": 1.5}, "mood": {"choice": "happy"}}}, qs)
    with pytest.raises(DecisionError):
        parse_answers({"answers": {"reply": {"noul": 0.5}, "mood": {"choice": "angry"}}}, qs)


async def test_systemone_http_client() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"answers": {"reply": {"type": "noul", "noul": 0.3}}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        dec = SystemOneDecider(http, "https://d/v1/systemone", None)
        ans = await dec.decide({"t": []}, {"reply": YesNo("?")})
    assert ans["reply"].probability == 0.3


async def test_a_bare_name_is_a_summons_and_the_next_line_is_the_ask() -> None:
    gate = Gate(("nova",), None)
    people = ("Ana", "Bob", "Nova")
    for text in ("Nova.", "Nova?", "Hey Nova!", "nova"):
        d = await gate.decide(line(text), (), "Nova", 0, people)
        assert d.evidence["rule"] == "summons", text
    # The 2026-11-05 scrum: "Nova." then the question without the name.
    hist = (line("Nova.", s=0),)
    ask = await gate.decide(line("Where is Dee?", s=4), hist, "Nova", 0, people)
    assert ask.respond
    assert ask.evidence["rule"] == "summoned"
    late = await gate.decide(line("Where is Dee?", s=30), hist, "Nova", 0, people)
    assert not late.respond
    answered = (*hist, line("I am listening.", "Nova", 2, is_self=True))
    after = await gate.decide(line("Never mind.", s=5), answered, "Nova", 0, people)
    assert not after.respond
    to_bob = await gate.decide(line("Bob, did you merge it?", s=3), hist, "Nova", 0, people)
    assert not to_bob.respond
    # More than the name is an address or a mention, not a summons.
    assert not gate.summons("Nova is here, great.")


async def test_the_decider_needs_more_certainty_in_a_group() -> None:
    gate = Gate(("nova",), FixedDecider(0.8))
    alone_ish = await gate.decide(line("What do you think?"), (), "Nova", 4, ())
    group = await gate.decide(line("What do you think?"), (), "Nova", 4, ("Ana", "Bob", "Nova"))
    assert alone_ish.respond
    assert not group.respond


class ChoiceDecider:
    def __init__(self, probs: dict[str, float]) -> None:
        self.probs = probs

    async def decide(
        self, state: dict[str, Any], questions: dict[str, Question]
    ) -> dict[str, Answer]:
        out: dict[str, Answer] = {}
        for name in questions:
            if name == "overlap":
                best = max(self.probs, key=self.probs.__getitem__)
                out[name] = Answer(choice=best, probabilities=self.probs)
            else:
                out[name] = Answer(probability=1.0 if name == "english" else 0.0)
        return out


async def test_an_unsure_to_the_assistant_counts_as_side_talk() -> None:
    unsure = Gate(("nova",), ChoiceDecider({"to_assistant": 0.6, "side_talk": 0.4}))
    sure = Gate(("nova",), ChoiceDecider({"to_assistant": 0.9, "side_talk": 0.1}))
    args = (line("Shall we put it on edge?"), (), "Nova", ("Ana", "Bob"), "The build is green.")
    assert (await unsure.judge(*args)).overlap == "side_talk"
    assert (await sure.judge(*args)).overlap == "to_assistant"


async def test_a_fallback_decider_answers_when_the_first_fails() -> None:
    from cumulus.gate.decider import FallbackDecider

    slow = FixedDecider(DecisionError("decision request failed: ReadTimeout"))
    quick = FixedDecider(0.9)
    answers = await FallbackDecider(slow, quick).decide({}, {"reply": YesNo("?")})
    assert answers["reply"].probability == 0.9
    with pytest.raises(DecisionError):
        await FallbackDecider(slow).decide({}, {"reply": YesNo("?")})
