from __future__ import annotations

import itertools
import json
from datetime import UTC, datetime, timedelta

import httpx
import pytest
from pydantic import SecretStr

from cumulus.agentlink.link import Briefing
from cumulus.brain import prompt
from cumulus.brain.llm import ChatClient, ChatRequest, ContentDelta, LlmError, StreamDone
from cumulus.brain.tools import DELEGATE, SPEAK, STREAMING_FIELDS, tool_schemas
from cumulus.brain.toolstream import ToolCompleted, ToolTextDelta
from cumulus.config.settings import Persona
from cumulus.protocol.catalog import load_catalog
from cumulus.session.transcript import Line, Transcript

T0 = datetime(2026, 10, 30, 9, 58, tzinfo=UTC)
PERSONA = Persona(name="Nova", personality="Shy cloud.", context="Builds clouds.")


def test_transcript_trim_keeps_prefix_stable_between_trims() -> None:
    tr = Transcript(max_lines=6)
    renders = []
    for i in range(12):
        tr.add(Line(T0 + timedelta(seconds=i), "Ana", f"line {i}"))
        renders.append(tr.render("Nova"))
    # Between trims each render extends the previous one (prefix-cache friendly).
    extended = sum(b.startswith(a) for a, b in itertools.pairwise(renders))
    assert extended >= 8
    assert len(tr.lines()) <= 6


def test_transcript_normalizes_and_caps_lines() -> None:
    tr = Transcript(max_line_chars=10)
    tr.add(Line(T0, "Ana", "   "))
    tr.add(Line(T0, "Ana", "a  b\n c " + "x" * 50))
    (only,) = tr.lines()
    assert only.text.startswith("a b c")
    assert len(only.text) == 10


def test_transcript_marks_self() -> None:
    tr = Transcript()
    tr.add(Line(T0, "Ana", "hi Nova"))
    tr.add(Line(T0, "ignored", "hello!", is_self=True))
    assert tr.render("Nova").splitlines()[-1].endswith("Nova (you): hello!")
    assert tr.last_self_index() == 1


def test_system_prompt_is_static_and_turn_details_go_last() -> None:
    tr = Transcript()
    tr.add(Line(T0, "Ana", "Nova, hi"))
    msgs = prompt.messages(PERSONA, tr, ["Ana"], "you were addressed by name")
    assert msgs[0]["content"] == prompt.system_prompt(PERSONA)
    assert "Nova" in msgs[0]["content"]
    assert msgs[1]["content"].rstrip().endswith("you were addressed by name")


def test_briefing_makes_the_persona_the_main_agent() -> None:
    brief = Briefing("Nova", "You are Nova, a cloud engineer.", "WHAT YOU REMEMBER\n- [org] x")
    text = prompt.system_prompt(PERSONA, brief)
    assert text.startswith("You are Nova, a cloud engineer.")
    assert "Shy cloud." not in text, "the local personality is only the fallback"
    assert "live video meeting" in text
    assert text.index("WHAT YOU REMEMBER") < text.index("How you take part")
    assert "Builds clouds." in text
    assert "Shy cloud." in prompt.system_prompt(PERSONA)


def test_transcript_record_keeps_everything_and_reads_since() -> None:
    tr = Transcript(max_lines=4)
    for i in range(10):
        tr.add(Line(T0, "Ana", f"line {i}"))
    assert len(tr.lines()) < 10
    nxt, lines = tr.record()
    assert nxt == 10
    assert [ln.text for ln in lines] == [f"line {i}" for i in range(10)]
    _, tail = tr.record(since=8)
    assert [ln.text for ln in tail] == ["line 8", "line 9"]
    assert tr.record(since=10)[1] == ()


def test_tool_schemas_follow_catalog_and_gate_delegation() -> None:
    names = {t["function"]["name"] for t in tool_schemas(load_catalog(), can_delegate=False)}
    assert SPEAK in names
    assert DELEGATE not in names
    schemas = tool_schemas(load_catalog(), can_delegate=True)
    speak = next(t for t in schemas if t["function"]["name"] == SPEAK)["function"]
    assert speak["parameters"]["properties"]["emotion"]["enum"] == list(load_catalog().emotions)
    assert speak["parameters"]["additionalProperties"] is False


def _sse(chunks: list[dict[str, object]]) -> bytes:
    body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
    return body.encode()


def _request() -> ChatRequest:
    return ChatRequest(
        model="m", messages=[], tools=[], temperature=0.0, max_tokens=50, priority=-5
    )


async def test_chat_client_streams_tools_and_reports_usage() -> None:
    seen: dict[str, object] = {}

    def handler(req: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(req.content)
        seen["auth"] = req.headers.get("authorization")
        args = '{"text": "Hello there."}'
        return httpx.Response(
            200,
            content=_sse(
                [
                    {"choices": [{"delta": {"content": "thinking aloud"}}]},
                    {
                        "choices": [
                            {
                                "delta": {
                                    "tool_calls": [
                                        {
                                            "index": 0,
                                            "id": "c1",
                                            "function": {"name": "speak", "arguments": args[:12]},
                                        }
                                    ]
                                }
                            }
                        ]
                    },
                    {
                        "choices": [
                            {
                                "delta": {
                                    "tool_calls": [
                                        {"index": 0, "function": {"arguments": args[12:]}}
                                    ]
                                },
                                "finish_reason": "tool_calls",
                            }
                        ]
                    },
                    {
                        "choices": [],
                        "usage": {
                            "prompt_tokens": 100,
                            "completion_tokens": 9,
                            "prompt_tokens_details": {"cached_tokens": 80},
                        },
                    },
                ]
            ),
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = ChatClient(http, "https://x/v1", SecretStr("k"), timeout_s=5)
        events = [e async for e in client.stream(_request(), STREAMING_FIELDS)]

    body = seen["body"]
    assert isinstance(body, dict)
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert body["priority"] == -5
    assert body["tool_choice"] == "required"
    assert seen["auth"] == "Bearer k"
    assert any(isinstance(e, ContentDelta) for e in events)
    speech = "".join(e.text for e in events if isinstance(e, ToolTextDelta))
    assert speech == "Hello there."
    completed = [e for e in events if isinstance(e, ToolCompleted)]
    assert completed[0].arguments == {"text": "Hello there."}
    done = events[-1]
    assert isinstance(done, StreamDone)
    assert (done.finish_reason, done.cached_tokens) == ("tool_calls", 80)


async def test_chat_client_omits_priority_when_unset_and_raises_on_http_error() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        assert "priority" not in json.loads(req.content)
        return httpx.Response(503, text="overloaded")

    req = ChatRequest(model="m", messages=[], tools=[], temperature=0.0, max_tokens=5)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = ChatClient(http, "https://x/v1", None, timeout_s=5)
        with pytest.raises(LlmError, match="HTTP 503"):
            _ = [e async for e in client.stream(req, STREAMING_FIELDS)]


async def test_network_errors_become_llm_errors() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=req)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = ChatClient(http, "https://x/v1", None, 5)
        req = ChatRequest(model="m", messages=[], tools=[], temperature=0, max_tokens=5)
        with pytest.raises(LlmError, match="ReadTimeout"):
            _ = [ev async for ev in client.stream(req, {})]


def test_extra_body_merges_into_the_request() -> None:
    req = ChatRequest(
        model="m",
        messages=[],
        tools=[],
        temperature=0,
        max_tokens=5,
        extra={"chat_template_kwargs": {"reasoning_effort": "low"}, "top_p": 0.95},
    )
    body = req.body()
    assert body["chat_template_kwargs"] == {"enable_thinking": False, "reasoning_effort": "low"}
    assert body["top_p"] == 0.95


def test_a_brain_option_replaces_the_model_and_not_the_priority() -> None:
    from cumulus.config.settings import BrainOption, BrainSettings

    main = BrainSettings(
        endpoint="gpu",
        model="big",
        priority=-10,
        temperature=0.6,
        options={"tiny": BrainOption(model="tiny", temperature=1.0, disable_thinking=False)},
        use="tiny",
    )
    tiny = main.pick("tiny")
    assert (tiny.model, tiny.temperature, tiny.disable_thinking, tiny.priority) == (
        "tiny",
        1.0,
        False,
        None,
    )
    assert tiny.max_tokens == main.max_tokens
    assert tiny.endpoint == "gpu"
    assert main.pick("main") is main
    with pytest.raises(ValueError, match="no brain option"):
        BrainSettings(endpoint="gpu", model="big", use="missing")
