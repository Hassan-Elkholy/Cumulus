"""Should the persona respond to this turn? (ARCHITECTURE §3.2)

Cheap signals first, a decision model only when they are not enough:
0. Summons: a line that is only the name ("<name>.", "Hey <name>?") calls it. It must
   answer, even in a group, and the next line or two from the room are the question
   ("<name>." … "Where is Ana?"), even without the name.
1. Name rule: the persona's name was said TO it ("<name>, …", "…, <name>?"). A mention
   ("reported by <name> yesterday") is not an address.
2. One-on-one rule: one other person is present (by headcount, not speaker label).
3. Follow-up rule: the line comes right after the persona asked something.
4. Addressee model: a confident, individual address to the persona. One-on-one
   or unknown headcount only: in a group call everyone talks into a microphone, and
   the model rated almost every line as meant for the persona (2026-11-04 scrum).
5. Decision model: "should a quiet teammate reply out loud now", compared against a
   threshold set by the eagerness dial (0 = only when named, 10 = chatty).
Every decision is returned with its evidence, so it can be logged and later
used to calibrate or fine-tune.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any

from cumulus.core.log import event
from cumulus.gate.addressee import AddresseeScorer
from cumulus.gate.decider import Decider, DecisionError, Question
from cumulus.gate.questions import ENGLISH, GOODBYE, OVERLAP, REPLY
from cumulus.session.transcript import Line

log = logging.getLogger(__name__)

# The addressee model counts only when it is confident the line is for the persona
# alone: not unclear, not a question to the whole room (those go to eagerness).
ADDRESSEE_MIN = 0.9
ADDRESSEE_MAX_GROUP = 0.3
ADDRESSEE_MAX_UNCLEAR = 0.5
# A name is an address when it opens or closes the line, not when it sits in the
# middle of a sentence or after a word that makes it a mention.
ADDRESS_EDGE_WORDS = 3
_MENTION_BEFORE = frozenset(
    [
        "by",
        "from",
        "to",
        "with",
        "about",
        "for",
        "of",
        "the",
        "at",
        "on",
        "than",
        "asked",
        "ask",
        "told",
        "tell",
        "and",
        "or",
    ]
)

# Words that may stand around a bare name without making it more than a summons.
_SUMMONS_FILLER = frozenset(
    ["hey", "hi", "hello", "yo", "ok", "okay", "oh", "so", "um", "uh", "and", "dear", "you"]
)
# After a summons or an address, lines from the room this soon are still to the persona.
SUMMONED_WINDOW_S = 12.0
# A group call has no patience for a wrong guess (2026-11-04): the decision model must
# be this sure before the persona answers a line that didn't name it.
GROUP_REPLY_MIN = 0.85
# A line said over the voice counts as said TO it only when the model is this sure
# (it mistook people's own discussion for that at 0.5-0.7 on real meetings).
OVERLAP_TO_ASSISTANT_MIN = 0.75
SUMMONED_LOOKBACK = 3


@dataclass(frozen=True, slots=True)
class LineJudgement:
    """What the decision model made of one line (None: not asked or it failed)."""

    english: float | None = None  # probability the line is English, not noise
    goodbye: float | None = None  # probability it is a farewell
    overlap: str | None = None  # said over the persona: an OVERLAP choice
    english_min: float = 0.2
    goodbye_min: float = 0.7

    @property
    def foreign(self) -> bool:
        return self.english is not None and self.english < self.english_min

    @property
    def farewell(self) -> bool | None:
        return None if self.goodbye is None else self.goodbye >= self.goodbye_min


def threshold(eagerness: float) -> float | None:
    """Decision-model probability needed to speak. None: never speak unprompted."""
    e = min(10.0, max(0.0, eagerness))
    if e < 0.5:
        return None
    return round(0.92 - 0.075 * e, 3)  # 1 -> 0.845 … 10 -> 0.17


@dataclass(frozen=True, slots=True)
class GateDecision:
    respond: bool
    reason: str
    evidence: dict[str, Any] = field(default_factory=dict)


class Gate:
    def __init__(
        self,
        names: tuple[str, ...],
        decider: Decider | None,
        followup_window_s: float = 25.0,
        addressee: AddresseeScorer | None = None,
        english_min: float = 0.2,
        goodbye_min: float = 0.7,
    ) -> None:
        if not names:
            raise ValueError("the persona needs at least one name")
        self._names = names
        self._addressee = addressee
        alternatives = "|".join(re.escape(n) for n in sorted(set(names), key=len, reverse=True))
        self._name_re = re.compile(rf"(?<![\w-])(?:{alternatives})(?![\w-])", re.IGNORECASE)
        self._decider = decider
        self._followup_s = followup_window_s
        self.english_min = english_min
        self.goodbye_min = goodbye_min

    @property
    def has_decider(self) -> bool:
        return self._decider is not None

    async def judge(
        self,
        line: Line,
        history: tuple[Line, ...],
        persona: str,
        participants: tuple[str, ...],
        said_over: str | None = None,
    ) -> LineJudgement:
        """Ask the decision model, in one go, what kind of line this is: English or noise,
        a goodbye, and (when it was said over the persona) a backchannel or not."""
        if self._decider is None:
            return LineJudgement()
        questions: dict[str, Question] = {"english": ENGLISH, "goodbye": GOODBYE}
        state: dict[str, Any] = {
            "assistant": persona,
            "people_in_call": len(participants),
            "before": history[-1].text[:300] if history else "",
            "latest": line.text[:400],
        }
        if said_over is not None:
            questions["overlap"] = OVERLAP
            state["assistant_was_saying"] = said_over[-300:]
        try:
            answers = await self._decider.decide(state, questions)
        except DecisionError as exc:
            event(log, "decider failed", logging.WARNING, error=str(exc)[:120])
            return LineJudgement()
        over = answers.get("overlap")
        overlap = over.choice if over is not None else None
        if (
            over is not None
            and overlap == "to_assistant"
            and (over.probabilities or {}).get("to_assistant", 1.0) < OVERLAP_TO_ASSISTANT_MIN
        ):
            overlap = "side_talk"  # not sure it was for the persona: give them the floor
        return LineJudgement(
            english=answers["english"].probability,
            goodbye=answers["goodbye"].probability,
            overlap=overlap,
            english_min=self.english_min,
            goodbye_min=self.goodbye_min,
        )

    def named(self, text: str) -> bool:
        return self._name_re.search(text) is not None

    def addressed(self, text: str) -> bool:
        """The name is said to the persona, not about it."""
        words = re.findall(r"[\w'-]+", text)
        for m in self._name_re.finditer(text):
            if text[m.end() : m.end() + 2].lower() in ("'s", "\u2019s"):
                continue
            before = re.findall(r"[\w'-]+", text[: m.start()])
            after = re.findall(r"[\w'-]+", text[m.end() :])
            if before and before[-1].lower() in _MENTION_BEFORE:
                continue
            if len(before) < ADDRESS_EDGE_WORDS or len(after) < ADDRESS_EDGE_WORDS:
                return True
            if len(words) <= 2 * ADDRESS_EDGE_WORDS + 1:
                return True
        return False

    def summons(self, text: str) -> bool:
        """The line is only the name, maybe with a greeting: it calls the persona."""
        words = [w.lower() for w in re.findall(r"[\w'-]+", text)]
        names = [w for w in words if self.named(w)]
        rest = [w for w in words if not self.named(w) and w not in _SUMMONS_FILLER]
        return bool(names) and not rest

    def _summoned(
        self, line: Line, history: tuple[Line, ...], participants: tuple[str, ...]
    ) -> bool:
        """It was just called or addressed and has not spoken since: this line is the ask."""
        if self._names_someone_else(line, participants):
            return False
        for prev in reversed(history[-SUMMONED_LOOKBACK:]):
            if prev.is_self or (line.at - prev.at).total_seconds() > SUMMONED_WINDOW_S:
                return False
            if self.summons(prev.text):
                return True
        return False

    def _names_someone_else(self, line: Line, participants: tuple[str, ...]) -> bool:
        """ "Bob, why…" right after the persona spoke is for Bob, not a follow-up."""
        for person in participants:
            first = person.split()[0] if person.split() else ""
            if (
                len(first) >= 2
                and person != line.speaker
                and not self.named(person)
                and re.search(rf"(?<![\w-]){re.escape(first)}(?![\w-])", line.text, re.IGNORECASE)
            ):
                return True
        return False

    async def decide(
        self,
        line: Line,
        history: tuple[Line, ...],
        persona: str,
        eagerness: float,
        participants: tuple[str, ...] = (),
    ) -> GateDecision:
        if self.summons(line.text):
            return GateDecision(
                True,
                "you were called by name and nothing else yet: answer in two or three words "
                "that you are listening (the question usually follows)",
                {"rule": "summons"},
            )
        if self.addressed(line.text):
            return GateDecision(True, "you were addressed by name", {"rule": "name"})
        if self._summoned(line, history, participants):
            return GateDecision(
                True,
                "someone called your name a moment ago; this line is most likely what they "
                "want from you",
                {"rule": "summoned"},
            )
        # By headcount: platforms can't always say WHO spoke (labels like "Someone"),
        # but with one other person in the room, every line is theirs, to us.
        others = [p for p in participants if not self.named(p)]
        if len(others) == 1:
            return GateDecision(True, "you are one-on-one with the speaker", {"rule": "one_on_one"})
        if self.named(line.text):
            return GateDecision(False, "you were mentioned, not addressed", {"rule": "mention"})
        prev = history[-1] if history else None
        if (
            prev is not None
            and prev.is_self
            and prev.text.rstrip().endswith("?")
            and (line.at - prev.at).total_seconds() <= self._followup_s
            and not self._names_someone_else(line, participants)
        ):
            # In a group, the next line after the persona is often for the room.
            return GateDecision(
                True,
                "the line came right after you asked something; it may answer you or may be "
                "for the room. Reply only if it clearly responds to you, otherwise stay_silent",
                {"rule": "followup"},
            )
        evidence: dict[str, Any] = {"eagerness": eagerness}
        if self._addressee is not None and len(others) < 2:
            try:
                s = await self._addressee.score(
                    line, history, persona, self._names, participants or (line.speaker,)
                )
            except Exception as exc:
                event(log, "addressee scorer failed", logging.WARNING, error=type(exc).__name__)
            else:
                evidence.update(
                    p_to_persona=round(s.to_persona, 3),
                    p_to_group=round(s.to_group, 3),
                    p_unclear=round(s.unclear, 3),
                )
                if (
                    s.to_persona >= ADDRESSEE_MIN
                    and s.to_group < ADDRESSEE_MAX_GROUP
                    and s.unclear < ADDRESSEE_MAX_UNCLEAR
                ):
                    return GateDecision(
                        True,
                        # A classifier guess, not a name: let the brain decline.
                        "the line might be meant for you (a guess: no one said your name); "
                        "answer only if it clearly is, otherwise stay_silent",
                        {"rule": "addressee", **evidence},
                    )
        tau = threshold(eagerness)
        if tau is not None and len(others) >= 2:
            tau = max(tau, GROUP_REPLY_MIN)
        if tau is None or self._decider is None:
            return GateDecision(False, "not addressed", {"rule": "none", **evidence})
        state = {
            "assistant": persona,
            "people_in_call": len(participants),
            "transcript": [
                {"who": f"{persona} (assistant)" if ln.is_self else ln.speaker, "text": ln.text}
                for ln in history[-6:]
            ],
            "latest": line.text,
        }
        try:
            answers = await self._decider.decide(state, {"reply": REPLY})
        except DecisionError as exc:
            event(log, "decider failed; staying quiet", logging.WARNING, error=str(exc))
            return GateDecision(False, "decider unavailable", {"rule": "error"})
        p = answers["reply"].probability or 0.0
        respond = p >= tau
        return GateDecision(
            respond,
            "the conversation seems to expect a reply from you" if respond else "not addressed",
            {"rule": "decider", "p_reply": round(p, 3), "threshold": tau, **evidence},
        )
