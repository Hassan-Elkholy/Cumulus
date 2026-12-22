# Benchmarks

## Avatar render speed (CPU WebGL, headless Chrome)

Source: `docs/benchmarks/avatar_fps_20261029T190209Z.json` (bench/avatar_fps.py). Laptop CPU, SwiftShader (Vulkan/Subzero), 640×480.

| Mode | fps mean | fps min |
|---|---|---|
| `?quality=low` | 35.6 | 32.9 |
| `?quality=low&state=speaking&talk=1` | 34.7 | 33.9 |
| `?quality=high` | 17.7 | 14.3 |

Verdict: `quality=low` (no MSAA) clears the 24 fps budget with headroom; `high` (MSAA) does not on CPU. The bot renders `low`; face features are antialiased in the shader, so the cost is only slightly softer silhouette edges. Re-run on the actual bot host before launch.

## Brain latency and behavior (live, 2026-10-29 evening)

`bench/llm_ttft.py`: four meeting scenarios (addressed question, greeting, line
meant for someone else, request needing delegation). Measured **from a laptop
over VPN**: ~77 ms RTT, and the GPUStack gateway adds ~250–300 ms even to a
3-token prompt (`GET /v1/models` ≈ 360 ms with connection reuse; ASR server
compute 80 ms vs 360 ms round trip). Subtract roughly 300–400 ms for a bot host
inside the datacenter.

| Model | Where | first token p50 / p90 | first speech p50 | right tool | valid args | stray text |
|---|---|---|---|---|---|---|
| qwen3.8-flash-next-fp8 | shared A6000 pool, ~95% busy with coding agents | 815 / 933 ms | 917 ms | 100% | 100% | 0% |
| gemma-4-12B-it QAT w4a16 (`cumulus-brain-gemma4-12b`) | dedicated idle L4 | 730 / 1232 ms | 919 ms | 100% | 100% | 0% |

Findings:
- Both models pick the right tool every time with `tool_choice=required`, and `auto` behaves the same with no speed difference, so grammar-constrained decoding costs nothing measurable.
- Qwen invented a standup update ("Yesterday I wrapped up…") until the prompt explicitly said the persona has no work of its own to report. Gemma never did.
- Qwen's replies sound more natural. Gemma's are plainer but correct.
- Most of the measured latency is the network path and the gateway. Next steps, in order: run the bot inside the datacenter; enable vLLM priority scheduling on the shared pool (ADR-0008); keep the dedicated small model as the fallback.

## Text-to-speech (cumulus-tts: Qwen3-TTS 1.7B Base + voice `sky`, L4)

From the laptop through the GPUStack gateway, with `HttpSynthesizer`: first
audio 270–290 ms warm (about 2 s on the first call after a start); on the worker
itself 140–190 ms. Synthesis runs about 4× faster than real time. Details:
deploy/gpustack/README.md.

## Speech-to-text (parakeet-ultra, per utterance)

Server compute 80 ms for a 2 s clip (real-time factor about 28×); 360 ms round trip from the laptop with a reused connection, 835 ms with a fresh TLS handshake. Hence the rule: one long-lived HTTP client per endpoint.

## Avatar inside a meeting page, in the container (2026-10-29)

`docker build -t cumulus .`, then the browser adapter joined the mock meeting
inside the container (Debian Chromium, SwiftShader, 8-core laptop). The render
loop is capped at 24 fps. Steady-state stats from the bridge: **15.9, 19.7,
17.2, 16.3 fps**. That is lower than the 35 fps of the standalone studio page,
because in a call Chromium also encodes our 640×480 camera track and decodes
remote media on the same CPU. A real meeting has the same costs.

**Correction (same night): most of that gap was a bug, not CPU cost.** The
bridge's frame throttle snapped to the 60 Hz `requestAnimationFrame` tick, so a
24 fps target ran at 60/3 = 20 fps at best. With an accumulating throttle:

| Camera (`browser.video_*`) | Steady fps in the container, in a call |
|---|---|
| 640×480 @ 24 | 23.9, 23.8, 23.6 |
| 480×360 @ 24 | 24.0, 24.0, 23.7 |

Both meet the budget. 480×360 leaves more headroom on a busier host.
