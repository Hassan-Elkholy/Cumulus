"""Typed decisions from "system one" models over the /v1/systemone protocol (ADR-0007).

A decision model reads a state plus typed questions and returns calibrated
probabilities in one pass. No text generation, nothing to parse.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Protocol

import httpx
from pydantic import SecretStr

MAX_STATE_CHARS = 12_000


class DecisionError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class YesNo:
    """A `noul` question: probability that the statement is true."""

    instructions: str


@dataclass(frozen=True, slots=True)
class Choice:
    instructions: str
    options: dict[str, str]  # value -> description


Question = YesNo | Choice


@dataclass(frozen=True, slots=True)
class Answer:
    probability: float | None = None  # for YesNo
    choice: str | None = None  # for Choice
    probabilities: dict[str, float] | None = None


class Decider(Protocol):
    async def decide(
        self, state: dict[str, Any], questions: dict[str, Question]
    ) -> dict[str, Answer]: ...


def build_request(state: dict[str, Any], questions: dict[str, Question]) -> dict[str, Any]:
    qs: dict[str, Any] = {}
    for name, q in questions.items():
        if isinstance(q, YesNo):
            qs[name] = {
                "type": "noul",
                "instructions": q.instructions,
                "criteria": {"true": "yes", "false": "no"},
            }
        else:
            qs[name] = {
                "type": "choice",
                "instructions": q.instructions,
                "criteria": dict(q.options),
            }
    text = json.dumps(state, ensure_ascii=False)
    if len(text) > MAX_STATE_CHARS:
        raise DecisionError("decision state too large")
    return {"state": state, "questions": qs}


def parse_answers(body: object, questions: dict[str, Question]) -> dict[str, Answer]:
    if not isinstance(body, dict) or not isinstance(body.get("answers"), dict):
        raise DecisionError("malformed decision response")
    out: dict[str, Answer] = {}
    for name, q in questions.items():
        raw = body["answers"].get(name)
        if not isinstance(raw, dict):
            raise DecisionError(f"missing answer for {name!r}")
        if isinstance(q, YesNo):
            p = raw.get("noul", raw.get("probability"))
            if not isinstance(p, int | float) or not 0.0 <= float(p) <= 1.0:
                raise DecisionError(f"bad probability for {name!r}")
            out[name] = Answer(probability=float(p))
        else:
            choice = raw.get("choice")
            if choice not in q.options:
                raise DecisionError(f"choice for {name!r} outside the options")
            probs = raw.get("probabilities")
            out[name] = Answer(
                choice=str(choice),
                probabilities={str(k): float(v) for k, v in probs.items()}
                if isinstance(probs, dict)
                else None,
            )
    return out


class SystemOneDecider:
    def __init__(
        self,
        http: httpx.AsyncClient,
        url: str,
        api_key: SecretStr | None,
        timeout_s: float = 2.0,
    ) -> None:
        self._http = http
        self._url = url
        self._headers = {"Content-Type": "application/json"}
        if api_key is not None:
            self._headers["Authorization"] = f"Bearer {api_key.get_secret_value()}"
        self._timeout = httpx.Timeout(timeout_s, connect=min(2.0, timeout_s))

    async def decide(
        self, state: dict[str, Any], questions: dict[str, Question]
    ) -> dict[str, Answer]:
        body = build_request(state, questions)
        try:
            resp = await self._http.post(
                self._url, json=body, headers=self._headers, timeout=self._timeout
            )
        except httpx.HTTPError as exc:
            raise DecisionError(f"decision request failed: {type(exc).__name__}") from exc
        if resp.status_code != httpx.codes.OK:
            raise DecisionError(f"decision failed: HTTP {resp.status_code}")
        try:
            return parse_answers(resp.json(), questions)
        except ValueError as exc:
            raise DecisionError("decision response was not JSON") from exc


class FallbackDecider:
    """Ask the first decider; if it fails or is too slow (its own timeout), the next.

    A big shared model is the best judge when it is free, and slow when someone else
    is prefilling a huge prompt; a small dedicated one is always quick. Questions are
    answered by one decider as a set, never mixed."""

    def __init__(self, *deciders: Decider) -> None:
        if not deciders:
            raise ValueError("FallbackDecider needs at least one decider")
        self._deciders = deciders

    async def decide(
        self, state: dict[str, Any], questions: dict[str, Question]
    ) -> dict[str, Answer]:
        last: DecisionError | None = None
        for decider in self._deciders:
            try:
                return await decider.decide(state, questions)
            except DecisionError as exc:
                last = exc
        assert last is not None
        raise last
