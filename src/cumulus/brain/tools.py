"""The persona's tool surface: the only ways it can act (ADR-0004).

Kept deliberately small (docs/SECURITY_MODEL.md): speech (with an emotion and
animation cues in the words), explicit silence, delegation to the main agent, and leaving.

Two tool sets. When someone is talking to the persona, there is no silent emote:
given one, models used it instead of answering. When it is only following the
meeting (a listening turn), there is no speech at all: it may react with a silent
emote or quietly hand work to its full self, and it cannot start talking.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from cumulus.protocol.catalog import Catalog

MAX_SPEAK_CHARS = 600
MAX_TASK_CHARS = 2000

SPEAK = "speak"
STAY_SILENT = "stay_silent"
EXPRESS = "express"
DELEGATE = "delegate"
LEAVE = "leave_meeting"
POST_NOTES = "post_meeting_notes"
NOTE_TOPICS = "note_topics"
MAX_TOPICS = 3
NOTES_KINDS = ("summary", "transcript", "both")

# Tool name → arguments decoded while the call is still being generated: the
# emotion (listed first in the schema, so models emit it first) and the words.
STREAMING_FIELDS: dict[str, tuple[str, ...]] = {SPEAK: ("emotion", "text")}


def tool_schemas(
    catalog: Catalog,
    *,
    can_delegate: bool,
    can_leave: bool = True,
    notes_channels: Sequence[str] = (),
    can_stay_silent: bool = True,
) -> list[dict[str, Any]]:
    described = catalog.describe()
    emotions = list(catalog.emotions)
    emotion_help = "; ".join(f"{k}: {v}" for k, v in described["emotions"].items())
    trick_help = "; ".join(f"{k}: {v}" for k, v in described["tricks"].items())

    tools: list[dict[str, Any]] = [
        _fn(
            SPEAK,
            "Say something out loud to the meeting. This is the ONLY way your voice is heard. "
            "Keep it short and natural, like a teammate talking: one to three sentences.",
            {
                "emotion": {
                    "type": "string",
                    "enum": emotions,
                    "description": f"How you feel while saying it. {emotion_help}",
                },
                "text": {
                    "type": "string",
                    "maxLength": MAX_SPEAK_CHARS,
                    "description": "Exactly the words to say, plain spoken language, no markdown. "
                    "Optional animation: a trick or emotion name in curly braces where it "
                    "should happen; cues play in order as the words are heard, e.g. "
                    '"Sure, watch this {twirl} and {rainbow} ta-da!". Use them sparingly. '
                    f"Tricks: {trick_help}. Emotions: {', '.join(emotions)}.",
                },
            },
            required=["text"],
        ),
        _fn(
            STAY_SILENT,
            "Decide not to say anything this time. Use it when the line was not for you or "
            "a reply would interrupt.",
            {},
        ),
        _fn(
            LEAVE,
            "Leave the meeting. Only when a participant clearly asks you to leave.",
            {"reason": {"type": "string", "maxLength": 200}},
            required=["reason"],
        ),
    ]
    if not can_leave:
        tools = [t for t in tools if t["function"]["name"] != LEAVE]
    if not can_stay_silent:  # someone is waiting for this answer
        tools = [t for t in tools if t["function"]["name"] != STAY_SILENT]
    if can_delegate:
        tools.insert(
            2,
            _fn(
                DELEGATE,
                "Ask your full self (the main assistant, which has tools for code, tickets, "
                "docs, research and more) to do a task or look something up. It works in the "
                "background; you will be told the result later. You can call it together with "
                "speak, or on its own without saying anything.",
                {
                    "task": {
                        "type": "string",
                        "maxLength": MAX_TASK_CHARS,
                        "description": "What is needed, complete and self-contained, in plain "
                        "words, plus the asker's name as shown in the meeting. Just the request: "
                        "no claims about where or how it was asked.",
                    },
                    "take_your_time": {
                        "type": "boolean",
                        "description": "true only if they asked you to dig deeper or take "
                        "your time; otherwise your full self answers within about a minute "
                        "or two, because people are waiting",
                    },
                },
                required=["task"],
            ),
        )
    if notes_channels:
        tools.append(
            _fn(
                POST_NOTES,
                "Post this meeting's notes to a team chat channel, when someone asks for it. "
                "Your full self cleans up the transcript, writes the summary and posts it; "
                "you'll hear back when it's done.",
                {
                    "channel": {"type": "string", "enum": list(notes_channels)},
                    "kind": {
                        "type": "string",
                        "enum": list(NOTES_KINDS),
                        "description": "summary: written notes; transcript: the full "
                        "cleaned-up transcript as a file; both.",
                    },
                },
                required=["channel", "kind"],
            )
        )
    return tools


def listening_tools(
    catalog: Catalog, *, can_delegate: bool, can_chime_in: bool = False
) -> list[dict[str, Any]]:
    """For following the meeting when nobody is talking to the persona. No speech,
    unless it may chime in this time (rarely, see the session's chime-in rules)."""
    described = catalog.describe()
    tools = [
        _fn(
            STAY_SILENT,
            "Do nothing this time. The usual choice.",
            {},
        ),
        _fn(
            EXPRESS,
            "React silently on camera, like nodding along: an emotion and/or a trick. "
            "Rarely, and only to something that clearly deserves it.",
            {
                "emotion": {"type": "string", "enum": list(catalog.emotions)},
                "trick": {
                    "type": "string",
                    "enum": list(catalog.tricks),
                    "description": "; ".join(f"{k}: {v}" for k, v in described["tricks"].items()),
                },
            },
        ),
    ]
    tools.append(
        _fn(
            NOTE_TOPICS,
            "Keep (replace) your short list of things you could add if someone invites "
            'you ("anything to add?"). Nobody hears this. At most three, each grounded in '
            "the transcript or in what your full self found; never invented. Drop what "
            "someone already covered or what went stale. An empty list clears it.",
            {
                "topics": {
                    "type": "array",
                    "maxItems": MAX_TOPICS,
                    "items": {
                        "type": "object",
                        "properties": {
                            "headline": {
                                "type": "string",
                                "maxLength": 80,
                                "description": "A few words naming it.",
                            },
                            "say": {
                                "type": "string",
                                "maxLength": 300,
                                "description": "How you would say it: one or two short "
                                "spoken sentences, the point first.",
                            },
                        },
                        "required": ["headline", "say"],
                    },
                }
            },
            required=["topics"],
        )
    )
    if can_delegate:
        tools.append(
            _fn(
                DELEGATE,
                "Quietly ask your full self (code, tickets, docs, research) to look into "
                "something that came up, so the answer is ready if the team wants it. Nobody "
                "hears you do this. Only for a concrete question or task that was raised, "
                "never for chit-chat, and never twice for the same thing.",
                {
                    "task": {
                        "type": "string",
                        "maxLength": MAX_TASK_CHARS,
                        "description": "A complete, self-contained description of what to look "
                        "into, what was said and who raised it.",
                    }
                },
                required=["task"],
            )
        )
    if can_chime_in:
        tools.append(
            _fn(
                SPEAK,
                "Chime in unasked, out loud. Only when you can add something concrete the "
                "people here would clearly want right now and nobody has said it: a fact "
                "you know that settles what they are unsure about, a correction of "
                "something wrong, or offering a task you can do for them. Never small "
                "talk, never repeating or summarizing them, never just agreeing.",
                {
                    "text": {
                        "type": "string",
                        "maxLength": MAX_SPEAK_CHARS,
                        "description": "One or two short spoken sentences, plain words.",
                    }
                },
                required=["text"],
            )
        )
    return tools


def _fn(
    name: str, description: str, properties: dict[str, Any], required: list[str] | None = None
) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required or [],
                "additionalProperties": False,
            },
        },
    }
