# 0007. Decisions through "system one" models on the /v1/systemone protocol
Status: accepted
Date: 2026-10-29

## Context
Some choices are classifications, not generation: should the persona reply,
which emotion fits, is the line addressed to the room. A generative LLM is slow
for these, needs output parsing, and can answer outside the option set.

A new model class ("system one" / decision models, popularized by TypeSafe's
closed Jev, 2026-09) reads a state plus typed questions (`noul` yes/no
probability, `choice` over runtime-supplied options, `score` on an ordinal
scale) and returns calibrated probabilities in one forward pass.

## Decision
A `Decider` protocol speaking the `/v1/systemone` wire format. Default backend:
**H2O-Lightning-4B** (H2O.ai, 2026-10-02, Apache-2.0, a Qwen3.5-4B fine-tune;
its card reports leading JevBench/ImageJevBench results among open models;
~88 ms per request on an L40S). Fallbacks: `LogprobDecider` (asks the brain LLM
for a single-token answer and reads the log-probabilities) and `RuleDecider`
(name match only). Every decision is logged as structured data for later
fine-tuning or calibration.

The gate calls the decider once per completed turn, not per audio frame, so
~100–200 ms on an L4 fits the budget, and it runs in parallel with
transcription finalization where possible.

## Rejected
- **Jev itself:** closed, hosted, and per-token priced.
- **LiquidAI d1-omni-600M:** LFM license with a revenue cap.
- **Von:** archived.
- **H2O-Lightning-31B:** Gemma terms and too slow for the loop.

## Consequences
Swapping decision models is a URL change. Thresholds per eagerness level live in
config and should be recalibrated whenever the decider model changes.

## Update 2026-11-09: measured, and the brain model wins

A bake-off on real meeting moments (docs/research/decider-bakeoff.md) put the
brain model itself first. It was asked for one token through `LogprobDecider`,
with no shim and stock vLLM. It scored 0.95 on reply, 0.85 on overlap, 0.95 on
English and 1.00 on goodbye, ahead of every dedicated 4B decision model.

The default is now a `logprob` decider on the brain's endpoint, with H2O-Lightning-4B
as `decider_fallback` on its own GPU for when the shared model is slow.
`/v1/systemone` stays supported as `kind: systemone`.

The decider now also answers, per line, whether it is English, whether it is a
goodbye, and what a line said over the voice is. That replaces the word lists,
which remain as the fallback.
