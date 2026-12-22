# 0004. The persona speaks only through the `speak` tool
Status: accepted
Date: 2026-10-29

## Context
A meeting bot that speaks by accident (reasoning leakage, an answer to someone
else's question, a model glitch) destroys trust quickly.

## Decision
Every action is a tool call: `speak`, `stay_silent`, `delegate`,
`leave_meeting`. Plain text output is discarded. To keep latency low, `speak`'s
`text` argument is parsed incrementally while it streams, and complete
sentences go to TTS before the call finishes.

## Rejected
- **"Content is speech, tools are actions."** It is lower latency by design,
  but any stray text becomes audible. The project owner prioritized never
  speaking by accident; incremental parsing recovers most of the latency.

## Consequences
We maintain a streaming JSON-argument parser (unit-tested against chunk
boundaries). Models with weak tool calling are disqualified as the brain.

## Update (2026-11-01)
`express` (a silent emote) was removed. Animation rides on `speak` as
`{cue}` markers in the text (a trick or emotion), fired as the voice reaches
them; one call can do trick, words, trick, trick. A tool-call loop would do
the same at a model round-trip per step, too slow for a voice.
A brain turn only runs when someone seems to be talking to the persona, so a
silent emote was never the right answer, yet the model often chose it instead
of replying.
