"""Decision models on stock vLLM: client-side prompt formats, answers from log-probabilities.

Each "system one" decision model was fine-tuned on its own prompt layout and answers with one
option label as its first generated token. We render that layout ourselves, send it as a raw
prompt to `/v1/completions` (`max_tokens=1`, `logprobs=20`), read the log-probabilities of the
option labels and renormalise over the options. Sources for every format are recorded in
`docs/research/decision-model-formats.md`.
"""

from __future__ import annotations

import asyncio
import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

import httpx
from pydantic import SecretStr

from cumulus.gate.decider import MAX_STATE_CHARS, Answer, Choice, DecisionError, Question, YesNo

TOP_LOGPROBS = 20
YES_VALUE = "true"
NO_VALUE = "false"
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


@dataclass(frozen=True, slots=True)
class Rendered:
    """A prompt plus, per option slot, the option value and the label token it is scored by."""

    prompt: str
    values: tuple[str, ...]
    labels: tuple[str, ...]


class PromptFormat(Protocol):
    """How one model family wants a (state, question) pair laid out, and read back."""

    # Text that sits between the prompt and the label token (" " for h2o, "" otherwise).
    label_prefix: str

    def render(self, state: dict[str, Any], question: Question) -> Rendered: ...

    def temperature(self, question: Question) -> float: ...


def state_text(state: dict[str, Any], *, compact: bool = False) -> str:
    separators = (",", ":") if compact else None
    text = json.dumps(state, ensure_ascii=False, separators=separators)
    if len(text) > MAX_STATE_CHARS:
        raise DecisionError("decision state too large")
    return text


def _slots(question: Question, yes_first: bool) -> list[tuple[str, str | None]]:
    """(value, description) per option. Yes/no questions get the fixed values true/false."""
    if isinstance(question, YesNo):
        pair: list[tuple[str, str | None]] = [(YES_VALUE, None), (NO_VALUE, None)]
        return pair if yes_first else pair[::-1]
    return list(question.options.items())


def _check_count(count: int, limit: int) -> None:
    if not 2 <= count <= limit:
        raise DecisionError(f"this format scores 2 to {limit} options, got {count}")


def _instructions(question: Question) -> str:
    return question.instructions.strip()


class H2oFormat:
    """h2oai/h2o-lightning-4b, one-way (causal) mode: serve_config.json layout "plain"."""

    label_prefix = " "  # the shim scores prompt + " " + label, i.e. a space-prefixed letter
    system = (
        "You are a decision engine. You read a record and answer one question about it "
        "by choosing exactly one option. Reply with a single letter."
    )
    letters = LETTERS + LETTERS.lower()
    choice_temperature = 0.75
    yes_no_temperature = 0.8

    def render(self, state: dict[str, Any], question: Question) -> Rendered:
        slots = _slots(question, yes_first=True)
        _check_count(len(slots), len(self.letters))
        labels = tuple(self.letters[: len(slots)])
        lines = []
        for label, (value, description) in zip(labels, slots, strict=True):
            if isinstance(question, YesNo):
                description = "the statement holds" if value == YES_VALUE else "it does not"
            lines.append(f"{label}) {value}: {description if description is not None else value}")
        instructions = _instructions(question) or "Answer the question below."
        user = "\n".join(
            [
                f"record: {state_text(state, compact=True)}",
                f"question: {instructions}",
                "options:",
                *lines,
            ]
        )
        prompt = (
            f"<|im_start|>system\n{self.system}<|im_end|>\n"
            f"<|im_start|>user\n{user.strip()}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\nAnswer:"
        )
        return Rendered(prompt, tuple(value for value, _ in slots), labels)

    def temperature(self, question: Question) -> float:
        return self.yes_no_temperature if isinstance(question, YesNo) else self.choice_temperature


class JevK5Format:
    """JevK5 4B (allebee/jevk5, jevk5/prompt.py). Plumb-4B uses the same layout."""

    label_prefix = ""
    system = (
        "Apply the supplied criterion to the supplied evidence. Choose exactly one listed "
        "option. Respond with only its uppercase letter, with no explanation or reasoning."
    )
    max_options = 16

    def __init__(self, temperature: float) -> None:
        self._temperature = temperature

    def render(self, state: dict[str, Any], question: Question) -> Rendered:
        slots = _slots(question, yes_first=True)
        _check_count(len(slots), self.max_options)
        labels = tuple(LETTERS[: len(slots)])
        options = []
        for label, (value, description) in zip(labels, slots, strict=True):
            if isinstance(question, YesNo):
                description = f"The proposition is {value}."
            options.append({"letter": label, "description": f"{value}: {description or value}"})
        if len(json.dumps(state, ensure_ascii=False)) > MAX_STATE_CHARS:
            raise DecisionError("decision state too large")
        user = json.dumps(
            {"evidence": state, "criterion": question.instructions, "options": options},
            ensure_ascii=False,
        )
        prompt = (
            f"<|im_start|>system\n{self.system}<|im_end|>\n"
            f"<|im_start|>user\n{user}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
        return Rendered(prompt, tuple(value for value, _ in slots), labels)

    def temperature(self, question: Question) -> float:
        return self._temperature


class MapikaFormat:
    """Mapika/decider-4b, plain layout, one question: raw text, no chat template."""

    label_prefix = ""
    letters = "ABCDEFGHIJ"  # the narrow (A)..(J) rendering; wider sets need two-letter labels

    def __init__(self, choice_temperature: float, yes_no_temperature: float) -> None:
        self._temperatures = (choice_temperature, yes_no_temperature)

    def render(self, state: dict[str, Any], question: Question) -> Rendered:
        slots = _slots(question, yes_first=False)  # the model's order is no, yes
        _check_count(len(slots), len(self.letters))
        labels = tuple(self.letters[: len(slots)])
        lines = []
        for label, (value, description) in zip(labels, slots, strict=True):
            if isinstance(question, YesNo):
                lines.append(f"({label}) {'yes' if value == YES_VALUE else 'no'}")
            else:
                lines.append(
                    f"({label}) {value}: {description}" if description else f"({label}) {value}"
                )
        text = _instructions(question) or "Which answer fits the context?"
        prompt = (
            f"Context:\n{state_text(state)}\n\nQuestion: {text}\nOptions:\n"
            + "\n".join(lines)
            + "\nAnswer: ("
        )
        return Rendered(prompt, tuple(value for value, _ in slots), labels)

    def temperature(self, question: Question) -> float:
        return self._temperatures[1 if isinstance(question, YesNo) else 0]


DEFAULT_CHAT_TEMPLATE = (
    "<|im_start|>system\n{system}<|im_end|>\n"
    "<|im_start|>user\n{user}<|im_end|>\n"
    "<|im_start|>assistant\n"
)


class GenericFormat:
    """A plain instruction prompt for any chat model. Not fine-tuned for decisions.

    `chat_template` is the model's template as a string with `{system}` and `{user}`
    placeholders, ending where the assistant's reply begins (add any empty think block there).
    """

    label_prefix = ""
    system = (
        "You are a careful decision maker. Answer with exactly one option letter and nothing else."
    )

    def __init__(
        self, chat_template: str = DEFAULT_CHAT_TEMPLATE, temperature: float = 1.0
    ) -> None:
        if "{system}" not in chat_template or "{user}" not in chat_template:
            raise ValueError("chat_template needs {system} and {user} placeholders")
        self._template = chat_template
        self._temperature = temperature

    def render(self, state: dict[str, Any], question: Question) -> Rendered:
        slots = _slots(question, yes_first=True)
        _check_count(len(slots), len(LETTERS))
        labels = tuple(LETTERS[: len(slots)])
        lines = []
        for label, (value, description) in zip(labels, slots, strict=True):
            if isinstance(question, YesNo):
                lines.append(f"{label}. {'yes' if value == YES_VALUE else 'no'}")
            else:
                lines.append(
                    f"{label}. {value}: {description}" if description else f"{label}. {value}"
                )
        text = _instructions(question) or "Which option fits the context?"
        user = (
            f"Context:\n{state_text(state)}\n\nQuestion: {text}\nOptions:\n"
            + "\n".join(lines)
            + "\n\nAnswer with the option letter only."
        )
        prompt = self._template.replace("{system}", self.system).replace("{user}", user)
        return Rendered(prompt, tuple(value for value, _ in slots), labels)

    def temperature(self, question: Question) -> float:
        return self._temperature


# Calibration temperatures: h2o from serve_config.json; JevK5 v0.3 and Plumb from their model
# cards / jevk5_config.json; Mapika from decider_config.json (v2.1). See the research note.
FORMATS: dict[str, Callable[[], PromptFormat]] = {
    "h2o": H2oFormat,
    "jevk5": lambda: JevK5Format(temperature=1.22),
    "plumb": lambda: JevK5Format(temperature=2.07),
    "mapika": lambda: MapikaFormat(choice_temperature=2.098, yes_no_temperature=2.795),
    "generic": GenericFormat,
    # Any ChatML model that thinks by default (Qwen3.x): an empty think block first.
    "chatml-nothink": lambda: GenericFormat(DEFAULT_CHAT_TEMPLATE + "<think>\n\n</think>\n\n"),
}


def probabilities(log_probs: list[float], temperature: float) -> list[float]:
    scaled = [value / max(temperature, 1e-3) for value in log_probs]
    peak = max(scaled)
    weights = [math.exp(value - peak) for value in scaled]
    total = sum(weights)
    return [weight / total for weight in weights]


class LogprobDecider:
    def __init__(
        self,
        http: httpx.AsyncClient,
        base_url: str,
        model: str,
        api_key: SecretStr | None,
        fmt: PromptFormat | str,
        timeout_s: float = 5.0,
        priority: int | None = None,
    ) -> None:
        if isinstance(fmt, str):
            if fmt not in FORMATS:
                raise ValueError(f"unknown prompt format {fmt!r}; known: {sorted(FORMATS)}")
            fmt = FORMATS[fmt]()
        self._http = http
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._format = fmt
        self._headers = {"Content-Type": "application/json"}
        if api_key is not None:
            self._headers["Authorization"] = f"Bearer {api_key.get_secret_value()}"
        self._timeout = httpx.Timeout(timeout_s, connect=min(2.0, timeout_s))
        self._priority = priority  # vLLM --scheduling-policy priority (lower = sooner)
        self._checked_labels: set[str] = set()
        self._can_tokenize = True  # gateways (GPUStack, LiteLLM) often hide /tokenize
        self._check_lock = asyncio.Lock()

    async def decide(
        self, state: dict[str, Any], questions: dict[str, Question]
    ) -> dict[str, Answer]:
        rendered = {name: self._format.render(state, q) for name, q in questions.items()}
        await self._check_labels({label for r in rendered.values() for label in r.labels})
        results = await asyncio.gather(
            *(self._answer(rendered[name], q) for name, q in questions.items())
        )
        return dict(zip(questions, results, strict=True))

    async def _post(self, url: str, body: dict[str, Any]) -> Any:
        try:
            resp = await self._http.post(
                url, json=body, headers=self._headers, timeout=self._timeout
            )
        except httpx.HTTPError as exc:
            raise DecisionError(f"decision request failed: {type(exc).__name__}") from exc
        if resp.status_code != httpx.codes.OK:
            raise DecisionError(f"decision failed: HTTP {resp.status_code}")
        try:
            return resp.json()
        except ValueError as exc:
            raise DecisionError("decision response was not JSON") from exc

    async def _check_labels(self, labels: set[str]) -> None:
        """Once per label: confirm it is a single token at the answer position (vLLM /tokenize)."""
        async with self._check_lock:
            root = self._base_url.removesuffix("/v1")
            for label in sorted(labels - self._checked_labels):
                if not self._can_tokenize:
                    return
                try:
                    body = await self._post(
                        f"{root}/tokenize",
                        {
                            "model": self._model,
                            "prompt": self._format.label_prefix + label,
                            "add_special_tokens": False,
                        },
                    )
                except DecisionError as exc:
                    if "HTTP 404" not in str(exc) and "HTTP 405" not in str(exc):
                        raise
                    # No tokenizer endpoint: labels missing from the answer are caught
                    # per request instead (see _answer).
                    self._can_tokenize = False
                    return
                count = body.get("count") if isinstance(body, dict) else None
                if count != 1:
                    raise DecisionError(f"label {label!r} is not a single token for this model")
                self._checked_labels.add(label)

    async def _answer(self, rendered: Rendered, question: Question) -> Answer:
        body = await self._post(
            f"{self._base_url}/completions",
            {
                "model": self._model,
                "prompt": rendered.prompt,
                "max_tokens": 1,
                "temperature": 0,
                "logprobs": TOP_LOGPROBS,
                **({"priority": self._priority} if self._priority is not None else {}),
            },
        )
        seen = _first_token_logprobs(body)
        floor = min(seen.values())
        log_probs = [seen.get(label, floor) for label in rendered.labels]
        if all(label not in seen for label in rendered.labels):
            raise DecisionError("none of the option labels were in the top log-probabilities")
        probs = probabilities(log_probs, self._format.temperature(question))
        by_value = dict(zip(rendered.values, probs, strict=True))
        if isinstance(question, YesNo):
            return Answer(probability=by_value[YES_VALUE])
        assert isinstance(question, Choice)
        best = max(by_value, key=lambda value: by_value[value])
        return Answer(choice=best, probabilities=by_value)


def _first_token_logprobs(body: object) -> dict[str, float]:
    """Top log-probabilities of the first generated token, keyed by stripped token text."""
    try:
        top = body["choices"][0]["logprobs"]["top_logprobs"][0]  # type: ignore[index]
        seen: dict[str, float] = {}
        for token, value in top.items():
            stripped = str(token).strip()
            seen[stripped] = max(float(value), seen.get(stripped, -math.inf))
    except (KeyError, IndexError, TypeError, AttributeError, ValueError) as exc:
        raise DecisionError("malformed decision response") from exc
    if not seen:
        raise DecisionError("malformed decision response")
    return seen
