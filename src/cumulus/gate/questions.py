"""The typed questions the persona asks a decision model (ADR-0007).

One place, so the live gate and the bake-off (`bench/decider_bakeoff.py`) ask exactly
the same thing. Each question names the fields of the state it reads.
"""

from __future__ import annotations

from cumulus.gate.decider import Choice, YesNo

# state: assistant, people_in_call, transcript[{who, text}], latest
REPLY = YesNo(
    "`assistant` is a quiet teammate in this call. Should it reply out loud to `latest` "
    "right now? True only if the latest line asks it something or clearly waits for its "
    "answer. False when people talk to each other, mention it in passing, or just "
    "acknowledge something it said."
)

# state: assistant, assistant_was_saying, people_in_call, latest
OVERLAP = Choice(
    "`assistant` was speaking (`assistant_was_saying`) when someone said `latest` over it. "
    "What is the latest line?",
    {
        "backchannel": "a short acknowledgement, laugh or filler (mm-hmm, yeah, right, "
        "haha): the assistant should keep talking",
        "to_assistant": "aimed at the assistant: tells it to stop, corrects it, or asks it "
        "something",
        "side_talk": "anything else people say: their own discussion, even about work",
        "noise": "nonsense words or a fragment with no meaning",
    },
)
OVERLAP_KEEP_TALKING = frozenset(["backchannel", "noise"])

# state: latest
ENGLISH = YesNo(
    "`latest` is a line from automatic speech recognition. Was it spoken in English? "
    "Fillers, hesitations and broken grammar still count as English; another language "
    "or nonsense words do not."
)

# state: before, latest
GOODBYE = YesNo(
    "Is `latest` a farewell that ends the call (bye, see you, have a nice day)? "
    "Acknowledgements such as okay, all right, yeah or thanks are not farewells."
)

BY_NAME = {"reply": REPLY, "overlap": OVERLAP, "english": ENGLISH, "goodbye": GOODBYE}
