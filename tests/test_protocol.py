from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from cumulus.avatar.controller import AvatarSnapshot
from cumulus.protocol.bridge import (
    MAX_MESSAGE_BYTES,
    BridgeError,
    core_adapter,
    parse_page_message,
)

FIXTURES = Path(__file__).parent / "fixtures" / "protocol"


def _files(kind: str, validity: str) -> list[Path]:
    files = sorted((FIXTURES / kind / validity).glob("*.json"))
    assert files, f"no fixtures in {kind}/{validity}"
    return files


@pytest.mark.parametrize("path", _files("page", "valid"), ids=lambda p: p.stem)
def test_valid_page_messages_parse(path: Path) -> None:
    msg = parse_page_message(path.read_text())
    assert msg.t == json.loads(path.read_text())["t"]


@pytest.mark.parametrize("path", _files("page", "invalid"), ids=lambda p: p.stem)
def test_invalid_page_messages_are_rejected(path: Path) -> None:
    with pytest.raises(BridgeError):
        parse_page_message(path.read_text())


def test_rejection_does_not_echo_payload() -> None:
    with pytest.raises(BridgeError) as err:
        parse_page_message('{"t":"error","where":"x","message":"' + "s3cr3t" * 100 + '"}')
    assert "s3cr3t" not in str(err.value)


def test_size_cap_applies_before_parsing() -> None:
    with pytest.raises(BridgeError, match="too large"):
        parse_page_message(" " * (MAX_MESSAGE_BYTES + 1))


@pytest.mark.parametrize("path", _files("core", "valid"), ids=lambda p: p.stem)
def test_valid_core_messages(path: Path) -> None:
    core_adapter.validate_json(path.read_text())


@pytest.mark.parametrize("path", _files("core", "invalid"), ids=lambda p: p.stem)
def test_invalid_core_messages(path: Path) -> None:
    with pytest.raises(ValidationError):
        core_adapter.validate_json(path.read_text())


def test_avatar_snapshot_produces_a_valid_core_message() -> None:
    snap = AvatarSnapshot(
        seq=1,
        base="idle",
        emotion="neutral",
        emotion_ttl_ms=0,
        trick=None,
        trick_seq=0,
        trick_remaining_ms=0,
    )
    core_adapter.validate_python(snap.to_message())
