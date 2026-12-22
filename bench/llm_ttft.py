"""Brain latency benchmark against a live OpenAI-compatible endpoint.

Measures, per request: time to first streamed event, to the first tool call, and
to the first character of speech (`speak.text`), plus whether the tool calls are
valid. Run:

    uv run python -m bench.llm_ttft --base-url https://host/v1 --model NAME \
        [--key-secret GPUSTACK_API_KEY] [--runs 6] [--tool-choice required|auto]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx

from cumulus.brain import prompt
from cumulus.brain.llm import ChatClient, ChatRequest, ContentDelta, StreamDone
from cumulus.brain.tools import STREAMING_FIELDS, tool_schemas
from cumulus.brain.toolstream import ToolCompleted, ToolStarted, ToolTextDelta
from cumulus.config.secrets import load_secrets
from cumulus.config.settings import DEFAULT_CONFIG_DIR, Persona
from cumulus.protocol.catalog import load_catalog
from cumulus.session.transcript import Line, Transcript

PERSONA = Persona(
    name="Nova",
    wake_words=("novah",),
    personality=(
        "A small, friendly cloud who is part of the engineering team. Shy and quiet: you "
        "rarely speak unless spoken to, you never interrupt, and you keep answers short. "
        "Warm, a little playful, honest when you don't know something."
    ),
    context=(
        "The team builds a cloud platform (virtual machines, storage, networking) and an "
        "internal AI assistant. Daily scrum happens every morning in Tandem."
    ),
)

SCENARIOS: dict[str, tuple[list[tuple[str, str]], str, str]] = {
    "addressed_question": (
        [
            ("Sam", "Morning everyone, let's start. Ana, you go first."),
            ("Ana", "Yesterday I finished the storage quota fix, today I'm on the API docs."),
            ("Sam", "Nice. Nova, are you there? Can you hear us okay?"),
        ],
        "you were addressed by name",
        "speak",
    ),
    "greeting": (
        [("Sam", "Oh look, Nova joined. Say hi to the team, Nova!")],
        "you were addressed by name",
        "speak",
    ),
    "not_for_you": (
        [
            ("Sam", "Ana, did the quota fix go out with yesterday's release?"),
            ("Ana", "Not yet, it's in the queue for tonight."),
        ],
        "the decision model was unsure whether this line was for you",
        "stay_silent",
    ),
    "needs_delegation": (
        [("Ana", "Nova, can you open a ticket for the login timeout bug we discussed?")],
        "you were addressed by name",
        "delegate",
    ),
}


@dataclass
class Sample:
    scenario: str
    ttfb_ms: float | None = None
    first_tool_ms: float | None = None
    first_speech_ms: float | None = None
    total_ms: float = 0.0
    tools: list[str] = field(default_factory=list)
    valid: bool = True
    expected_tool_called: bool = False
    content_chars: int = 0
    prompt_tokens: int | None = None
    cached_tokens: int | None = None
    completion_tokens: int | None = None
    speech: str = ""
    error: str | None = None


def build_transcript(lines: list[tuple[str, str]]) -> Transcript:
    t0 = datetime(2026, 10, 30, 9, 58, tzinfo=UTC)
    tr = Transcript()
    for i, (speaker, text) in enumerate(lines):
        tr.add(Line(t0 + timedelta(seconds=6 * i), speaker, text))
    return tr


async def run_one(client: ChatClient, model: str, scenario: str, tool_choice: str) -> Sample:
    lines, reason, expected = SCENARIOS[scenario]
    request = ChatRequest(
        model=model,
        messages=prompt.messages(PERSONA, build_transcript(lines), ["Sam", "Ana"], reason),
        tools=tool_schemas(load_catalog(), can_delegate=True),
        temperature=0.6,
        max_tokens=300,
        tool_choice="required" if tool_choice == "required" else "auto",
    )
    sample = Sample(scenario)
    start = time.perf_counter()

    def ms() -> float:
        return round((time.perf_counter() - start) * 1000, 1)

    try:
        async for ev in client.stream(request, STREAMING_FIELDS):
            if sample.ttfb_ms is None:
                sample.ttfb_ms = ms()
            if isinstance(ev, ToolStarted) and sample.first_tool_ms is None:
                sample.first_tool_ms = ms()
            elif isinstance(ev, ToolTextDelta) and ev.field == "text":
                if sample.first_speech_ms is None:
                    sample.first_speech_ms = ms()
                sample.speech += ev.text
            elif isinstance(ev, ContentDelta):
                sample.content_chars += len(ev.text)
            elif isinstance(ev, ToolCompleted):
                sample.tools.append(ev.name)
                sample.valid &= ev.arguments is not None
            elif isinstance(ev, StreamDone):
                sample.prompt_tokens = ev.prompt_tokens
                sample.cached_tokens = ev.cached_tokens
                sample.completion_tokens = ev.completion_tokens
    except Exception as exc:
        sample.error = f"{type(exc).__name__}: {exc}"[:300]
    sample.total_ms = ms()
    sample.expected_tool_called = expected in sample.tools
    return sample


def _p(values: list[float], q: float) -> float | None:
    if not values:
        return None
    values = sorted(values)
    return values[min(len(values) - 1, int(q * (len(values) - 1) + 0.5))]


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--key-secret", default="GPUSTACK_API_KEY")
    ap.add_argument("--runs", type=int, default=6)
    ap.add_argument("--tool-choice", choices=["required", "auto"], default="required")
    ap.add_argument("--out", type=Path, default=Path("docs/benchmarks"))
    args = ap.parse_args()

    secrets = load_secrets(DEFAULT_CONFIG_DIR / "secrets.env")
    async with httpx.AsyncClient() as http:
        client = ChatClient(http, args.base_url, secrets.get(args.key_secret), timeout_s=60)
        samples: list[Sample] = []
        for _ in range(args.runs):
            for scenario in SCENARIOS:
                s = await run_one(client, args.model, scenario, args.tool_choice)
                samples.append(s)
                print(json.dumps(asdict(s), ensure_ascii=False))

    ok = [s for s in samples if s.error is None]
    summary = {
        "model": args.model,
        "tool_choice": args.tool_choice,
        "when": datetime.now(UTC).isoformat(timespec="seconds"),
        "requests": len(samples),
        "errors": len(samples) - len(ok),
        "ttfb_ms_p50": _p([s.ttfb_ms for s in ok if s.ttfb_ms is not None], 0.5),
        "ttfb_ms_p90": _p([s.ttfb_ms for s in ok if s.ttfb_ms is not None], 0.9),
        "first_speech_ms_p50": _p(
            [s.first_speech_ms for s in ok if s.first_speech_ms is not None], 0.5
        ),
        "first_speech_ms_p90": _p(
            [s.first_speech_ms for s in ok if s.first_speech_ms is not None], 0.9
        ),
        "valid_tool_args_rate": round(sum(s.valid for s in ok) / max(1, len(ok)), 3),
        "expected_tool_rate": {
            sc: round(statistics.fmean(s.expected_tool_called for s in ok if s.scenario == sc), 2)
            for sc in SCENARIOS
            if any(s.scenario == sc for s in ok)
        },
        "stray_content_rate": round(sum(s.content_chars > 0 for s in ok) / max(1, len(ok)), 3),
    }
    print(json.dumps(summary, indent=2))
    args.out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    name = f"llm_ttft_{args.model.replace('/', '_')}_{args.tool_choice}_{stamp}.json"
    (args.out / name).write_text(
        json.dumps({"summary": summary, "samples": [asdict(s) for s in samples]}, indent=2)
    )


if __name__ == "__main__":
    asyncio.run(main())
