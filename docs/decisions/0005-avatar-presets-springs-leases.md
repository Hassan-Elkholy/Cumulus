# 0005. Avatar: parametric 3D, spring-driven presets, leased overlays
Status: accepted
Date: 2026-10-29

## Context
The avatar must look polished, switch between any two states smoothly, show
listening, thinking and speaking unmistakably, and must never get stuck in an
emotion because a model forgot to reset it.

## Decision
- three.js renderer. Every visual parameter is a spring toward a target. States,
  emotions and tricks are preset data, so blending between any pair is automatic.
- The base state is derived from pipeline facts, never set by the LLM. Emotions
  are TTL leases, tricks are one-shot. Snapshots are idempotent with a
  heartbeat. The renderer enforces expiry locally and falls back to calm if
  the controller goes silent.
- The talking motion follows the voice's loudness from the in-page analyser. No lip-sync.

## Rejected
- **Baked animation clips (Blender → glTF).** Blending arbitrary pairs needs
  hand-made transitions, and iterating requires a DCC round-trip.
- **Neural talking heads (MuseTalk, LivePortrait).** GPU cost per session,
  uncanny results, and the mascot is not a human face.
- **2D (Rive/Lottie).** The owner wants 3D.
- **The LLM driving base states.** Models forget to reset, and that is exactly
  the stuck-avatar failure.

## Consequences
Visual quality depends on shader and preset tuning, so the studio app is a
first-class deliverable. CPU rendering in headless Chromium sets a performance
budget (≥ 24 fps at 640×480) that the shaders must respect; benchmarked in
`docs/benchmarks/`.
