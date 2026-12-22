# 0006. Model stack (as of 2026-10-29)
Status: accepted. Items marked *bake-off* are provisional until measured on our hardware
Date: 2026-10-29

## Context
Self-hosted, licenses free of fees and non-commercial terms, latency budget of
about 1.5 s from a person finishing to the persona's first sound. Hardware: 2×
NVIDIA L4 (24 GB, ~300 GB/s) for speech models, a shared A6000 pool serving
`qwen3.8-flash-next-fp8`, and a CPU-only bot host.

Sources: Hugging Face API (sorted by date), vendor model cards, leaderboards.
All dates are original release dates.

## Decision

| Role | Pick | Runner-up | License |
|---|---|---|---|
| VAD | Silero VAD (ONNX, CPU) | — | MIT |
| End of turn | pipecat-ai/smart-turn-v3 (2025-09, ONNX, CPU) | — | BSD-2 |
| Addressee | pipecat-ai/audience rc2.1 (2026-10-14, ONNX, CPU) | name rules only | Apache-2.0 |
| Decision gate | h2oai/h2o-lightning-4b (2026-10-02, `/v1/systemone`) | LLM log-prob fallback | Apache-2.0 |
| Streaming STT | mistralai/Voxtral-Mini-4B-Realtime-2602 (2026-01) *bake-off* | per-utterance batch on the existing `parakeet-ultra` endpoint | Apache-2.0 / CC-BY-4.0 |
| Brain | `qwen3.8-flash-next-fp8`, thinking off, prefix-cached *bake-off* | small-model fallback, see 0008 | per model card |
| TTS | Qwen/Qwen3-TTS-12Hz-1.7B-Base on vLLM-Omni, one registered voice (2026-11-01) | Ming-3.0-tts-0.5B (MIT; no streaming server yet) | Apache-2.0 |
| Voice creation | Qwen3-TTS-12Hz-1.7B-VoiceDesign: design from a description, then clone the chosen take into the Base model | — | Apache-2.0 |

The first milestone uses what already runs: per-utterance transcription on
`parakeet-ultra` (non-streaming, but an utterance takes ~100–300 ms), and the
brain on `qwen3.8-flash-next-fp8`. Streaming STT is an upgrade behind the same
`Transcriber` protocol.

## Rejected (license)
Wav2Lip (research-only weights), Coqui XTTS (CPML, non-commercial), Fish Audio
drama/S2 (non-commercial), Higgs TTS 3 (research/creator-only), Voxtral-4B-TTS
(CC-BY-NC), Orpheus (Llama-derived weights), LFM Open License models such as
LFM3, LFM2.5 and d1-omni (revenue cap, then paid), LiveKit turn-detector
(LiveKit model license), TEN turn detection (conditional Apache), MeetingBaaS
meet-teams-bot (ELv2). NVIDIA Open Model License / OpenMDW models
(parakeet_realtime_eou, Nemotron-3-Diarization) are free but custom; not used
unless a later ADR accepts their exact terms.

## Rejected (fit)
- **open-jev:** untrained reconstruction with random weights.
- **Von (wfzyx/von):** Apache-2.0 and fast, but archived upstream.
- **gpt-oss-20b as the brain fallback:** superseded by newer small models (0008).
- **Speech-to-speech models (Moshi, Qwen-Omni):** tool calling and multi-party
  turn-taking are not reliable enough yet.
- **Diarization models for v1:** per-participant tracks and the platform's
  speaker indicator come first (ARCHITECTURE §3.1).

## Consequences
Every role sits behind a protocol with an OpenAI-compatible or `/v1/systemone`
client, so a better model next month is a config change plus a benchmark run.

## Update 2026-11-01: TTS chosen by ear

Artificial Analysis's open-weights board that week: Fish Audio Drama 3 (#1,
35B MoE, research/community license), Breeze TTS 2 (#3, non-commercial),
Ming-3.0-tts (#4, MIT, 0.5B), Voxtral TTS (non-commercial); Qwen3-TTS was not
ranked. Ming-3.0-tts was the only permissive contender, so it was A/B tested
against Qwen3-TTS on the same lines and the same voice description. The owner
preferred Qwen3-TTS ("the others sound old and professional"). Qwen3-TTS also
streams today (vLLM-Omni, about 60 ms to first audio on the L4 when warm);
Ming has no streaming server.

Voice design samples a new voice per request, so the chosen take is registered
once as a voice on the Base model and every request names it. The full recipe
is in deploy/gpustack/README.md.

