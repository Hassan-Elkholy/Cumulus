"""Messages between the core and a page (injected bridge or local client).

Page messages are UNTRUSTED: the meeting page's own JavaScript can call the
bridge (docs/SECURITY_MODEL.md). They are size-capped before parsing, then
validated against a closed set of strict models. Anything else is rejected.
Mirrors `web/packages/protocol`. `tests/fixtures/protocol` keeps the two in step.
"""

from __future__ import annotations

import json
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

PROTOCOL_VERSION = 1
MAX_MESSAGE_BYTES = 64 * 1024
# 0.5 s of 16 kHz mono PCM16 = 16000 bytes → base64 ≈ 21336 chars.
MAX_AUDIO_B64_CHARS = 21_400
STREAM_ID = Annotated[str, Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_.:{}-]+$")]
B64 = r"^[A-Za-z0-9+/]*={0,2}$"


class BridgeError(ValueError):
    """A page message was rejected (too large, malformed, or not allowed)."""


class _Msg(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


# -- page → core ---------------------------------------------------------------


class Hello(_Msg):
    t: Literal["hello"]
    v: int


class Audio(_Msg):
    """Remote audio: 16 kHz mono little-endian PCM16, base64."""

    t: Literal["audio"]
    stream: STREAM_ID
    seq: Annotated[int, Field(ge=0)]
    pcm: Annotated[str, Field(max_length=MAX_AUDIO_B64_CHARS, pattern=B64)]


class Track(_Msg):
    t: Literal["track"]
    stream: STREAM_ID
    state: Literal["added", "ended"]


class Playback(_Msg):
    """Whether the persona's voice is audibly playing right now."""

    t: Literal["playback"]
    playing: bool
    id: Annotated[str, Field(max_length=64)] | None = None


class Media(_Msg):
    """The page acquired or released one of our virtual devices."""

    t: Literal["media"]
    kind: Literal["camera", "mic"]
    active: bool


class Stats(_Msg):
    t: Literal["stats"]
    fps: Annotated[float, Field(ge=0, le=240)]
    frame_ms: Annotated[float, Field(ge=0, le=10_000)]


class PageError(_Msg):
    t: Literal["error"]
    where: Annotated[str, Field(max_length=64)]
    message: Annotated[str, Field(max_length=500)]


PageMessage = Annotated[
    Hello | Audio | Track | Playback | Media | Stats | PageError, Field(discriminator="t")
]
_page_adapter: TypeAdapter[PageMessage] = TypeAdapter(PageMessage)


def parse_page_message(raw: str | bytes) -> PageMessage:
    """Validate one untrusted page message. Raises `BridgeError` on anything unexpected."""
    size = len(raw) if isinstance(raw, bytes) else len(raw.encode("utf-8", "surrogatepass"))
    if len(raw) > MAX_MESSAGE_BYTES or size > MAX_MESSAGE_BYTES:
        raise BridgeError("message too large")
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise BridgeError("not JSON") from exc
    if not isinstance(data, dict):
        raise BridgeError("not an object")
    try:
        return _page_adapter.validate_python(data)
    except ValidationError as exc:
        # Report only the message type and error kinds, never the payload.
        kinds = sorted({e["type"] for e in exc.errors()})
        raise BridgeError(f"invalid {str(data.get('t'))[:20]!r} message: {kinds}") from exc


# -- core → page -----------------------------------------------------------------


class Say(_Msg):
    """A chunk of the persona's voice: mono PCM16 at `rate`, base64."""

    t: Literal["say"]
    id: Annotated[str, Field(max_length=64)]
    seq: Annotated[int, Field(ge=0)]
    rate: Annotated[int, Field(ge=8000, le=48000)]
    pcm: Annotated[str, Field(pattern=B64)]
    last: bool


class Flush(_Msg):
    t: Literal["flush"]


class Pause(_Msg):
    """Hold the voice where it is (someone talks over it); queued audio waits."""

    t: Literal["pause"]


class Resume(_Msg):
    t: Literal["resume"]


class AvatarMsg(_Msg):
    t: Literal["avatar"]
    seq: Annotated[int, Field(ge=0)]
    base: str
    emotion: str
    emotion_ttl_ms: Annotated[int, Field(ge=0)]
    trick: str | None
    trick_seq: Annotated[int, Field(ge=0)]
    trick_remaining_ms: Annotated[int, Field(ge=0)]


class PageConfig(_Msg):
    t: Literal["config"]
    width: Annotated[int, Field(ge=160, le=1920)]
    height: Annotated[int, Field(ge=120, le=1080)]
    fps: Annotated[int, Field(ge=5, le=60)]


CoreMessage = Annotated[
    Say | Flush | Pause | Resume | AvatarMsg | PageConfig, Field(discriminator="t")
]
core_adapter: TypeAdapter[CoreMessage] = TypeAdapter(CoreMessage)
