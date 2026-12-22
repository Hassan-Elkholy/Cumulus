# 0002. A thin pipeline of our own; reuse trained models, not a voice framework
Status: accepted
Date: 2026-10-29

## Context
Voice-agent frameworks (Pipecat, LiveKit Agents, TEN) are built around 1:1
calls over their own transports. We have multi-party meetings, audio arriving from
a browser bridge, speech only through a `speak` tool, a decision gate, and an
avatar state machine.

## Decision
Write the pipeline ourselves with asyncio (hearing → turns → gate → brain →
voice). Reuse the *models* from that ecosystem directly as ONNX on CPU:
Silero VAD, pipecat smart-turn v3, pipecat audience, later tone and
backchannel-detector.

## Rejected
- **Pipecat as the runtime (BSD-2).** Good library, but our flow fights its
  frame model (tool-gated speech, multi-party gating), and it brings a large
  dependency surface that conflicts with the "small, vetted, pinned" rule.
  Revisit if our pipeline grows framework-shaped.
- **LiveKit Agents.** Tied to LiveKit rooms, and the turn-detector weights carry
  a non-permissive model license.
- **TEN.** The license is "Apache with conditions" (NOASSERTION on GitHub).

## Consequences
We own interruption handling and turn logic, which is a few hundred lines with
tests. Model upgrades stay drop-in because each model sits behind a protocol.
