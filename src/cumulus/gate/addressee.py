"""Is this line addressed to the persona? Pipecat Audience (ADR-0006), behind a protocol.

The model reads the line, who said it, a short "card" for each person who might
be addressed, and the last few lines, then scores each person, the whole group,
and "unclear". It was trained mostly on multi-character game dialogue, so the
gate uses it conservatively: only a confident, individual address counts
(see `Gate`). Inference is ~7 ms on CPU and runs off the event loop.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from cumulus.session.transcript import Line

PERSONA_ID = "persona"
MAX_OTHERS = 7  # the model accepts at most 8 people present
MAX_HISTORY = 4
MAX_ALIASES = 4


@dataclass(frozen=True, slots=True)
class AddresseeScore:
    to_persona: float
    to_group: float
    unclear: float


class AddresseeScorer(Protocol):
    async def score(
        self,
        line: Line,
        history: tuple[Line, ...],
        persona_name: str,
        persona_aliases: tuple[str, ...],
        participants: tuple[str, ...],
    ) -> AddresseeScore: ...


class AudienceScorer:
    """Runs the vendored Audience runtime on the fetched model files."""

    def __init__(
        self, model_dir: Path, threads: int = 2, role: str = "the team's AI assistant"
    ) -> None:
        from cumulus.vendor.audience.harness.addressee.classifier import (
            load_classifier,
        )

        self._model: Any = load_classifier(model_dir, threads=threads, precision="fp16")
        self._role = role

    async def score(
        self,
        line: Line,
        history: tuple[Line, ...],
        persona_name: str,
        persona_aliases: tuple[str, ...],
        participants: tuple[str, ...],
    ) -> AddresseeScore:
        request = build_request(
            line, history, persona_name, persona_aliases, participants, self._role
        )
        answer = await asyncio.to_thread(self._model.answer, request)
        return AddresseeScore(
            to_persona=float(answer.addressed.get(PERSONA_ID, 0.0)),
            to_group=float(answer.to_group),
            unclear=float(answer.unclear),
        )


def build_request(
    line: Line,
    history: tuple[Line, ...],
    persona_name: str,
    persona_aliases: tuple[str, ...],
    participants: tuple[str, ...],
    role: str,
) -> Any:
    """Map a meeting moment onto Audience's request schema (ids are opaque, labels are names)."""
    from cumulus.vendor.audience.contracts.schemas.addressee import (
        AddresseeRequest,
        HistoryLine,
    )
    from cumulus.vendor.audience.contracts.schemas.person_card import Feature, PersonCard

    recent = history[-MAX_HISTORY:]
    # Everyone the model will see gets an id and a card: people present, recent
    # speakers (who may have left or be labeled differently) and the speaker.
    heard = [ln.speaker for ln in recent if not ln.is_self]
    names = [
        n for n in dict.fromkeys((*participants, *heard, line.speaker)) if n and n != persona_name
    ]
    ids = {name: f"p{i}" for i, name in enumerate(names, start=1)}
    speaker_id = ids.get(line.speaker, "p0")
    persona = PersonCard(
        id=PERSONA_ID,
        label=persona_name,
        aliases=[a for a in persona_aliases if a.lower() != persona_name.lower()][:MAX_ALIASES],
        features=[Feature(key="role", value=role)],
    )
    others = [PersonCard(id=ids[n], label=n) for n in names if ids[n] != speaker_id][:MAX_OTHERS]
    known = {PERSONA_ID, speaker_id, *(c.id for c in others)}

    def who(ln: Line) -> str:
        return PERSONA_ID if ln.is_self else ids.get(ln.speaker, "p0")

    past = [
        HistoryLine(speaker=who(ln), to=[], text=ln.text[:400])
        for ln in recent
        if who(ln) in known  # beyond the cap of people present: the schema rejects them
    ]
    return AddresseeRequest(
        speaker=speaker_id,
        speaker_label=line.speaker,
        text=line.text[:400],
        present=[persona, *others],
        history=past,
    )
