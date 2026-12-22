# 0003. Media through an in-page bridge, not OS virtual devices
Status: accepted
Date: 2026-10-29

## Context
Platforms without bot APIs must be joined with a real browser. The bot needs a
camera (the avatar), a microphone (the voice), and the other participants'
audio.

## Decision
An init script overrides `getUserMedia`/`enumerateDevices` to return a canvas
track and a WebAudio track, and taps remote audio by wrapping
`RTCPeerConnection`. It talks to the core over a Playwright binding (CDP).

## Rejected
- **v4l2loopback + PulseAudio/PipeWire sinks.** Kernel module breakage across
  kernel versions, needs privileged containers, gives mixed audio only, and
  separates the voice clock from the avatar's mouth.
- **`--use-file-for-fake-video-capture`.** Static or file-fed only, exposes
  telltale fake device labels, and has no audio-level coupling.
- **A WebSocket from the page to the core.** Opens a port that any page or
  local process could talk to, and needs a token inside the page.

## Consequences
No root and no kernel modules. Per-participant audio when the platform uses one
track per peer. The injected code must be defensive and small (CONVENTIONS §5).
Chromium quirk: remote WebRTC audio only flows into WebAudio when the stream
is also attached to a (muted) media element. The capture code does that.
