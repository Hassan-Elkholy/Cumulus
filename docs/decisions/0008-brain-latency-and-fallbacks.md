# 0008. Brain: shared big model with priority first, small dedicated model as fallback
Status: accepted (fallback choice pending bake-off)
Date: 2026-10-29

## Context
The brain must reach first token in < 300 ms with tool calling on every turn.
Spoken output consumes only ~3–4 tokens/s, so decode speed above ~25 tok/s
barely matters. **Time to first token under load is the whole game.** Our big
model (`qwen3.8-flash-next-fp8`, ~180B total / 6B active, Qwen Community
License) shares a vLLM pool with a team of coding agents.

## Decision
1. Use `qwen3.8-flash-next-fp8` with `chat_template_kwargs.enable_thinking=false`,
   a static system prompt first (prefix-cache hits), and a bounded transcript.
2. Send `priority: -10` on every brain request (`brain.priority` in config;
   lower runs earlier). This takes effect once the pool runs vLLM with
   `--scheduling-policy priority` (GPUStack "Backend Parameters"). Verified
   plumbing (2026-10-29): vLLM's OpenAI server accepts `priority`; GPUStack's
   proxy forwards unknown body fields untouched; the sglang-router
   (`sglang-processor`) forwards `priority`. Caveat: a non-zero priority is
   **rejected** by vLLM servers *not* started with the priority policy, so the
   client sends it only when `brain.priority` is set. The server flag is an
   infrastructure change for the owner to make, not us.
3. If TTFT under load still misses the budget, use a dedicated small model on a
   free L4. Candidates for the bake-off, all without fees:
   - `pipecat-ai/phonellm-mini-alpha-2`: tuned for voice agents with tools; BSD-2
     plus NVIDIA Nemotron Open Model License (keep the notice; no revenue cap).
     30B/3B MoE, needs 4-bit to fit an L4.
   - `CohereLabs` North Mini Code 1.0 (2026-06): Apache-2.0, 30B/3B, best
     tau2 score in Artificial Analysis's small class.
   - Gemma 4 12B (2026-06): Apache-2.0 for this generation, dense, FP8 ≈ 12 GB.

## Rejected
- **gpt-oss-20b:** older than the candidates above.
- **LFM2.5/LFM3:** revenue-capped license.
- **SGLang's native `priority` schedule policy:** open bug, kills the scheduler (sglang#43161).
- **Thinking on:** reasoning tokens before the first `speak` blow the budget.

## Consequences
`bench/llm_ttft.py` measures TTFT and tool-call validity against any endpoint,
with and without background load. Results go to `docs/benchmarks/`.

License note (Qwen Community License 1.0, read 2026-10-29): free. A separate
license is needed only for a "Model as a Service" or "AI Work Assistant"
*business*. Internal use is exempt as long as the model's outputs are not made
available to third parties. Meetings with external guests deserve a second look.
The open-source project ships no model and defaults to none.
