"""Streaming client for OpenAI-compatible chat completions with tools."""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import httpx
from pydantic import SecretStr

from cumulus.brain.toolstream import ToolCallAssembler, ToolEvent
from cumulus.core.log import event

log = logging.getLogger(__name__)

MAX_SSE_LINE_BYTES = 1 << 20


class LlmError(RuntimeError):
    """The endpoint failed or returned something we cannot use."""


@dataclass(frozen=True, slots=True)
class ContentDelta:
    """Plain text outside tool calls. The session discards it (ADR-0004)."""

    text: str


@dataclass(frozen=True, slots=True)
class StreamDone:
    finish_reason: str | None
    prompt_tokens: int | None
    cached_tokens: int | None
    completion_tokens: int | None


StreamEvent = ContentDelta | ToolEvent | StreamDone


@dataclass(frozen=True, slots=True)
class ChatRequest:
    model: str
    messages: Sequence[dict[str, Any]]
    tools: Sequence[dict[str, Any]]
    temperature: float
    max_tokens: int
    tool_choice: Literal["auto", "required"] = "required"
    disable_thinking: bool = True
    priority: int | None = None
    extra: Mapping[str, Any] = field(default_factory=dict)  # merged into the body

    def body(self) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": list(self.messages),
            "tools": list(self.tools),
            "tool_choice": self.tool_choice,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if self.disable_thinking:
            body["chat_template_kwargs"] = {"enable_thinking": False}
        if self.priority is not None:
            body["priority"] = self.priority
        for key, value in self.extra.items():
            if isinstance(value, dict) and isinstance(body.get(key), dict):
                body[key] = {**body[key], **value}
            else:
                body[key] = value
        return body


class ChatClient:
    def __init__(
        self,
        http: httpx.AsyncClient,
        base_url: str,
        api_key: SecretStr | None,
        timeout_s: float,
    ) -> None:
        self._http = http
        self._url = base_url.rstrip("/") + "/chat/completions"
        self._headers = {"Content-Type": "application/json"}
        if api_key is not None:
            self._headers["Authorization"] = f"Bearer {api_key.get_secret_value()}"
        self._timeout = httpx.Timeout(timeout_s, connect=min(5.0, timeout_s))

    async def stream(
        self, request: ChatRequest, streaming_fields: dict[str, tuple[str, ...]]
    ) -> AsyncIterator[StreamEvent]:
        """Network failures (timeouts, resets) surface as LlmError, like HTTP errors:
        a slow or dropped model call must cost one turn, never the session."""
        try:
            async for ev in self._stream(request, streaming_fields):
                yield ev
        except httpx.HTTPError as exc:
            raise LlmError(f"chat completion failed: {type(exc).__name__}") from exc

    async def _stream(
        self, request: ChatRequest, streaming_fields: dict[str, tuple[str, ...]]
    ) -> AsyncIterator[StreamEvent]:
        assembler = ToolCallAssembler(streaming_fields)
        finish: str | None = None
        usage: dict[str, Any] = {}
        async with self._http.stream(
            "POST", self._url, json=request.body(), headers=self._headers, timeout=self._timeout
        ) as resp:
            if resp.status_code != httpx.codes.OK:
                detail = (await resp.aread())[:300].decode("utf-8", "replace")
                raise LlmError(f"chat completion failed: HTTP {resp.status_code}: {detail}")
            async for line in resp.aiter_lines():
                if len(line) > MAX_SSE_LINE_BYTES:
                    raise LlmError("SSE line exceeds size limit")
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                except json.JSONDecodeError:
                    event(log, "unparseable SSE chunk skipped", logging.DEBUG)
                    continue
                if chunk.get("usage"):
                    usage = chunk["usage"]
                for choice in chunk.get("choices") or []:
                    delta = choice.get("delta") or {}
                    if delta.get("content"):
                        yield ContentDelta(str(delta["content"]))
                    if delta.get("tool_calls"):
                        for ev in assembler.feed(list(delta["tool_calls"])):
                            yield ev
                    if choice.get("finish_reason"):
                        finish = str(choice["finish_reason"])
        for ev in assembler.finish():
            yield ev
        details = usage.get("prompt_tokens_details") or {}
        yield StreamDone(
            finish_reason=finish,
            prompt_tokens=usage.get("prompt_tokens"),
            cached_tokens=details.get("cached_tokens"),
            completion_tokens=usage.get("completion_tokens"),
        )
