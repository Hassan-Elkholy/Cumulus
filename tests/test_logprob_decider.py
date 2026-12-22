from __future__ import annotations

import json
import math
from typing import Any

import httpx
import pytest

from cumulus.gate.decider import Choice, DecisionError, YesNo
from cumulus.gate.logprob_decider import FORMATS, GenericFormat, LogprobDecider, probabilities

STATE = {"ticket": "printer is on fire"}
YES_NO = YesNo("Is this urgent?")
CHOICE = Choice("Who should handle it?", {"fire": "the fire brigade", "it": "IT support"})


class FakeServer:
    """Stands in for vLLM: records requests, answers /tokenize and /completions."""

    def __init__(self, top: dict[str, float] | None = None, single_token: bool = True) -> None:
        self.top = top if top is not None else {"A": -0.1, "B": -2.3}
        self.single_token = single_token
        self.completions: list[dict[str, Any]] = []
        self.tokenized: list[str] = []

    def handle(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if request.url.path == "/tokenize":
            self.tokenized.append(body["prompt"])
            return httpx.Response(200, json={"count": 1 if self.single_token else 2})
        assert request.url.path == "/v1/completions"
        self.completions.append(body)
        return httpx.Response(200, json={"choices": [{"logprobs": {"top_logprobs": [self.top]}}]})

    def decider(self, fmt: str | Any) -> LogprobDecider:
        client = httpx.AsyncClient(transport=httpx.MockTransport(self.handle))
        return LogprobDecider(client, "http://vllm:8000/v1", "m", None, fmt)


def test_h2o_prompt_snapshot() -> None:
    rendered = FORMATS["h2o"]().render(STATE, CHOICE)
    assert rendered.labels == ("A", "B")
    assert rendered.prompt == (
        "<|im_start|>system\nYou are a decision engine. You read a record and answer one "
        "question about it by choosing exactly one option. Reply with a single letter."
        "<|im_end|>\n<|im_start|>user\n"
        'record: {"ticket":"printer is on fire"}\nquestion: Who should handle it?\noptions:\n'
        "A) fire: the fire brigade\nB) it: IT support<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\nAnswer:"
    )


def test_jevk5_prompt_snapshot() -> None:
    rendered = FORMATS["jevk5"]().render(STATE, YES_NO)
    assert rendered.values == ("true", "false")
    user = json.dumps(
        {
            "evidence": STATE,
            "criterion": "Is this urgent?",
            "options": [
                {"letter": "A", "description": "true: The proposition is true."},
                {"letter": "B", "description": "false: The proposition is false."},
            ],
        },
        ensure_ascii=False,
    )
    assert rendered.prompt == (
        "<|im_start|>system\nApply the supplied criterion to the supplied evidence. Choose "
        "exactly one listed option. Respond with only its uppercase letter, with no "
        f"explanation or reasoning.<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def test_mapika_prompt_snapshot_orders_no_before_yes() -> None:
    rendered = FORMATS["mapika"]().render(STATE, YES_NO)
    assert rendered.values == ("false", "true")
    assert rendered.prompt == (
        'Context:\n{"ticket": "printer is on fire"}\n\nQuestion: Is this urgent?\n'
        "Options:\n(A) no\n(B) yes\nAnswer: ("
    )


def test_generic_prompt_snapshot() -> None:
    fmt = GenericFormat("<s>[SYS]{system}[USR]{user}[AST]")
    rendered = fmt.render(STATE, CHOICE)
    assert rendered.prompt.startswith("<s>[SYS]You are a careful decision maker.")
    assert rendered.prompt.endswith(
        "Options:\nA. fire: the fire brigade\nB. it: IT support\n\n"
        "Answer with the option letter only.[AST]"
    )
    with pytest.raises(ValueError, match="placeholders"):
        GenericFormat("no placeholders")


def test_plumb_shares_the_jevk5_prompt_with_its_own_temperature() -> None:
    assert FORMATS["plumb"]().render(STATE, CHOICE) == FORMATS["jevk5"]().render(STATE, CHOICE)
    assert FORMATS["plumb"]().temperature(CHOICE) == 2.07


def test_probabilities_apply_temperature() -> None:
    plain = probabilities([math.log(0.8), math.log(0.2)], 1.0)
    assert plain == pytest.approx([0.8, 0.2])
    flat = probabilities([math.log(0.8), math.log(0.2)], 2.0)  # sqrt weights: 0.894 vs 0.447
    assert flat == pytest.approx([2 / 3, 1 / 3])


async def test_yes_no_normalises_over_options_only() -> None:
    server = FakeServer({"A": math.log(0.6), "B": math.log(0.2), "the": math.log(0.1)})
    fmt = GenericFormat(temperature=1.0)
    answers = await server.decider(fmt).decide(STATE, {"urgent": YES_NO})
    assert answers["urgent"].probability == pytest.approx(0.75)
    request = server.completions[0]
    assert (request["max_tokens"], request["temperature"], request["logprobs"]) == (1, 0, 20)


async def test_choice_matches_space_prefixed_labels_and_picks_argmax() -> None:
    server = FakeServer({" A": -3.0, " B": -0.2})
    answers = await server.decider("h2o").decide(STATE, {"who": CHOICE})
    answer = answers["who"]
    assert answer.choice == "it"
    assert answer.probabilities is not None
    assert sum(answer.probabilities.values()) == pytest.approx(1.0)
    assert server.tokenized == [" A", " B"]  # label checked with its leading space


async def test_missing_label_gets_the_floor() -> None:
    server = FakeServer({"A": -0.5, "x": -4.0})  # B absent: floor = min seen = -4.0
    answers = await server.decider(GenericFormat(temperature=1.0)).decide(STATE, {"u": YES_NO})
    expected = math.exp(-0.5) / (math.exp(-0.5) + math.exp(-4.0))
    assert answers["u"].probability == pytest.approx(expected)


async def test_labels_are_checked_once_and_questions_run_concurrently() -> None:
    server = FakeServer()
    decider = server.decider(GenericFormat())
    await decider.decide(STATE, {"a": YES_NO, "b": CHOICE})
    await decider.decide(STATE, {"a": YES_NO})
    assert server.tokenized == ["A", "B"]
    assert len(server.completions) == 3


@pytest.mark.parametrize(
    "top",
    [{"x": -1.0, "y": -2.0}, {}],
)
async def test_no_label_in_top_raises(top: dict[str, float]) -> None:
    with pytest.raises(DecisionError):
        await FakeServer(top).decider(GenericFormat()).decide(STATE, {"u": YES_NO})


async def test_malformed_response_raises() -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/tokenize":
            return httpx.Response(200, json={"count": 1})
        return httpx.Response(200, json={"choices": []})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
    decider = LogprobDecider(client, "http://vllm:8000/v1", "m", None, "generic")
    with pytest.raises(DecisionError, match="malformed"):
        await decider.decide(STATE, {"u": YES_NO})


async def test_multi_token_label_and_http_errors_raise() -> None:
    with pytest.raises(DecisionError, match="single token"):
        await FakeServer(single_token=False).decider("generic").decide(STATE, {"u": YES_NO})

    def boom(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500)

    client = httpx.AsyncClient(transport=httpx.MockTransport(boom))
    decider = LogprobDecider(client, "http://vllm:8000/v1", "m", None, "generic")
    with pytest.raises(DecisionError, match="HTTP 500"):
        await decider.decide(STATE, {"u": YES_NO})


def test_too_many_options_and_unknown_format() -> None:
    many = Choice("pick", {str(i): "x" for i in range(11)})
    with pytest.raises(DecisionError):
        FORMATS["mapika"]().render(STATE, many)
    client = httpx.AsyncClient()
    with pytest.raises(ValueError, match="unknown prompt format"):
        LogprobDecider(client, "http://x/v1", "m", None, "nope")
