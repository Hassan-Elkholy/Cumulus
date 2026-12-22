# Decision models on real meeting moments (2026-11-09)

Which model should answer the persona's quick questions (ADR-0007)? We scored
candidates on labelled moments from real team meetings, not on leaderboards.

## Method

- **Eval set:** 366 labelled items from 8 recorded meetings (stand-ups, a table
  chat), plus a few synthetic lines for rare cases. The data stays private, outside
  this repo. Questions, worded exactly as in `src/cumulus/gate/questions.py`:
  - `reply` (131): should a quiet teammate answer this line out loud?
  - `overlap` (54): said over its voice, is it a backchannel, aimed at it, side talk,
    or noise?
  - `english` (131): was it spoken in English, as opposed to another language or
    speech-recognition nonsense?
  - `goodbye` (51): is it a farewell that ends the call?
- **Readout:** one token, `temperature 0`, label log-probabilities renormalised over
  the options (`LogprobDecider`, client-side prompt formats per model family).
- **Serving:** stock vLLM 0.31 on GPUStack. The 4B models ran one at a time on a
  24 GB L4. Latency is measured from a laptop through the GPUStack gateway, so it
  includes a VPN hop.
- **Harness:** `bench/decider_bakeoff.py EVAL.jsonl --model … --format …`.

## Results (accuracy; p50 latency)

| model | reply | overlap | english | goodbye | p50 |
|---|---|---|---|---|---|
| Qwen3.8-Flash-Next FP8 (the brain, shared; `chatml-nothink`) | **0.954** | **0.852** | 0.946 | **1.000** | ~350 ms |
| H2O-Lightning-4B (`h2o`) | 0.908 | 0.685 | 0.947 | 0.980 | ~220 ms |
| Mapika decider-4b v2.1 (`mapika`) | 0.900 | 0.611 | **0.954** | 0.961 | ~230 ms |
| JevK5 4B v0.3 (`jevk5`) | 0.877 | 0.556 | **0.954** | 0.941 | ~225 ms |

Plumb-4B was not run: it is a JevK5 v0.2 derivative and scored below JevK5 v0.3 on
JevBench. The same Qwen with its default template (thinking on) scored about 0.3:
it puts `<think>` first, so an empty think block is required.

On calibration, Qwen also had the lowest ECE on every question (0.01 to 0.08).

## What we took from it

- **Primary decider: the brain model itself.** It costs one token, and the prompt
  prefix is cached. It is the most accurate on everything that matters for not
  being annoying.
- **Fallback: H2O-Lightning-4B on its own GPU**, used when the shared model is slow
  or busy (`FallbackDecider`, primary timeout 1.5 s). A big prefill from another
  user can stall the shared model for many seconds; the small one never waits on it.
- **The weak spot is `overlap`.** At 0.47 to 0.71 confidence, every model sometimes
  takes people's own discussion for a line aimed at the persona. So "aimed at it"
  needs ≥ 0.75, and in a group an unnamed line needs ≥ 0.85 before it answers
  (`gate/policy.py`).
- **Wording mattered more than the model** for `english` and `goodbye`. Telling the
  model that fillers and broken grammar still count as English, and that "okay" is
  not a farewell, moved H2O from 0.63 to 0.95 and from 0.77 to 0.98.

## Licenses

All four sets of weights are Apache-2.0; see `decision-model-formats.md` for each
format's sources. A model built from them inherits notes about its training data
(some CC-BY-SA and non-commercial sets), which are flagged there.
