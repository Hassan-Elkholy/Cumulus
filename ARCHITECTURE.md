# Architecture

The service puts an AI persona into video meetings as a real participant. The
persona has an animated 3D avatar as its camera, its own synthetic voice as its
microphone, and it hears the meeting live. It speaks only when it decides to
and can hand real work to a bigger agent (its "main agent"). Personas are
configuration; Tandem is the first platform; nothing in the core is specific to
either.

This document describes the system as it is. Decisions and their rejected
alternatives live in `docs/decisions/`.

---

## 1. Shape of the system

```
                         ┌──────────────── control plane ────────────────┐
  chat ─▶ main agent ─MCP─▶ /mcp      /v1/sessions   /v1/schedules     │  (HTTP, bearer token,
  CLI ─────────────HTTP────▶   scheduler · presence policy (auto-leave)   │   localhost by default)
                         └───────────────────────┬───────────────────────┘
                                                 │ start / stop / configure
                         ┌───────────────────────▼───────────────────────┐
                         │                    Session                     │  one per meeting presence
                         │                                                │
  meeting ◀─▶ Adapter ──▶│ Hearing ─▶ Turns ─▶ Gate ─▶ Brain ─▶ Voice ───▶│──▶ Adapter ─▶ meeting
  (Tandem, local, …)     │   VAD·STT   smart-turn  audience  LLM+tools TTS│
                         │   speaker   end-of-turn decision                │
                         │   fusion                 model                  │
                         │                       │                         │
                         │        AvatarController (leases, watchdog) ────▶│──▶ renderer in page
                         └───────────────────────┼───────────────────────┘
                                                 │ delegate(task) / results
                                                 ▼
                                 the main agent
```

Three deployable parts:

| Part | Language | Where it runs |
|---|---|---|
| **Core service** (`src/cumulus/`) | Python 3.12, asyncio | The bot host: CPU only, a headless Chromium per browser session |
| **Web packages** (`web/`) | TypeScript | Avatar renderer and in-page media bridge (injected into meeting pages), studio, local client, mock meeting |
| **Model endpoints** | external | GPU servers behind OpenAI-compatible HTTP: STT, TTS, LLM, decision model. Small ONNX models (VAD, end-of-turn, addressee) run on the bot host's CPU |

## 2. Adapters: one contract, many meeting apps

An adapter is a **sense and a hand** for one platform. It turns the platform
into a stream of normalized events plus a few outputs. Everything else, from
hearing to deciding, speaking and animating, is shared.

```python
class MeetingAdapter(Protocol):
    capabilities: AdapterCapabilities  # video_out, per_participant_audio, active_speaker, chat
    async def join(self, target: MeetingTarget) -> None
    async def leave(self) -> None
    def events(self) -> AsyncIterator[AdapterEvent]
    async def play_audio(self, chunk: PcmChunk) -> None   # the persona's voice
    async def flush_audio(self) -> None                   # barge-in: stop speaking now
    async def show_avatar(self, snapshot: AvatarSnapshot) -> None
```

`AdapterEvent` is one of: `Joined`, `Left(reason)`, `ParticipantsChanged(names)`,
`ActiveSpeakers(names)`, `AudioFrames(stream_id, seq, pcm16@16k, participant?)`,
`StreamEnded`, `Playback(playing)`, `RenderStats`, `AdapterError`. (Chat
messages are a planned addition.)

Adapters shipped:

| Adapter | Transport | Notes |
|---|---|---|
| `local` | WebSocket to a page served on 127.0.0.1 (`cumulus talk`) | Talk to the persona from your own browser with your microphone. Origin-checked, one-time token from the URL fragment, one client at a time. The fastest dev loop, and it proves the contract is not Tandem-shaped |
| `mock` | Browser adapter against `web/apps/mock-meeting` | A fake meeting app with WebRTC loopback, used by the contract tests |
| `tandem` | Browser adapter against Tandem's web client | Selectors isolated in one module. See `docs/platforms/tandem.md` |

Every adapter passes the shared contract suite in `tests/contract/`.

### 2.1 Browser adapters and the in-page bridge

Platforms without a bot API are joined with a real Chromium (Playwright,
system Chrome, `--headless=new`). We do **not** use OS-level virtual devices
(v4l2loopback, PulseAudio sinks). An init script (`web/packages/inject`) runs
before the page's own code and:

- **Camera:** owns a `<canvas>` where the avatar renderer draws, and
  `canvas.captureStream()` is the camera track.
- **Microphone:** owns an `AudioContext`. Voice chunks from the core are
  scheduled into a `MediaStreamAudioDestinationNode`, which is the mic track.
  An `AnalyserNode` on the same graph drives the avatar's talking motion, so
  mouth movement and sound share one clock.
- **Devices:** overrides `getUserMedia` and `enumerateDevices` so the page
  sees a virtual camera and microphone. It hands out clones, so a page that stops
  a track does not kill the source.
- **Hearing:** wraps `RTCPeerConnection` and taps every remote audio track
  through an AudioWorklet that downsamples to 16 kHz mono PCM16. Each track is
  a separate stream, so speakers arrive pre-separated when the platform uses
  one track per participant.
- **Self-echo guard:** some pages route our own microphone back to us (mic
  tests, previews, loopbacks). While our voice plays, each remote stream's
  loudness envelope is correlated with our own output envelope, allowing up to
  400 ms of delay. A stream that tracks it is dropped for good, so the persona
  never hears or interrupts itself.

The bridge between page and core is a **Playwright binding over CDP** (no
network port, nothing for other pages to connect to). Messages are JSON,
validated against `cumulus.protocol` (pydantic) on the Python side and
`@cumulus/protocol` on the TypeScript side, with shared fixtures in
`tests/fixtures/protocol/` that both test suites validate. Messages are size-capped
and rate-limited; unknown types are dropped. **No secret ever crosses into the
page.**

## 3. The session pipeline

### 3.1 Hearing
`AudioFrames` → **VAD** (Silero, ONNX, CPU; an energy VAD for tests) →
utterance segmenter (600 ms of silence ends an utterance; clicks are dropped by
voiced duration) → **end of turn** (pipecat smart-turn v3.2 on the last 8 s,
opt-in: an utterance it calls unfinished is held for up to `turn_hold_s` (1 s) and merged
with the continuation; its Whisper log-mel front end is numpy, matched to
`transformers` within 1e-7) → **STT** (`Transcriber` protocol; OpenAI-compatible
endpoint, one request per turn) → transcript line.

*Planned:* a streaming STT behind the same protocol.

**Speaker attribution** is a fusion, because no single signal is reliable
under crosstalk and noise:
1. the stream itself, when the platform gives per-participant tracks (strongest);
2. the platform's active-speaker indicator, aligned in time with the utterance;
3. voice fingerprints of enrolled teammates (later milestone).

Each utterance carries a `speaker` plus a `speaker_confidence`. Downstream code
never treats the speaker label as authentication (see `docs/SECURITY_MODEL.md`).

### 3.2 The gate: should the persona respond?
Runs once per completed turn, never per audio frame.

1. **Hard rules** (free): the persona's name or a wake word is said, the
   line follows up directly on what the persona just said, or the speaker is the
   only other person present (one-on-one) → respond.
2. **Addressee** (pipecat-ai/audience rc2.1, vendored runtime, ONNX on CPU, ~7 ms;
   opt-in with `models.local.addressee: audience`): counts only when it is confident
   the line is for the persona *alone* (≥ 0.9, not a group line, not unclear). It was
   trained mostly on game dialogue, so a line to the whole room goes to step 3.
3. **Decision model** (`Decider` protocol, speaks the `/v1/systemone` wire format,
   e.g. H2O-Lightning-4B): `noul` question "a shy teammate would reply now",
   given the recent transcript and room state.

`respond = rule_hit or confident_individual_address or p_reply ≥ τ(eagerness)`, where
`eagerness ∈ [0, 10]` maps to thresholds. At 0 the persona responds only
when named; at 10 it chimes in freely. Every decision is logged as structured
data (inputs, probabilities, outcome). That log is the future fine-tuning set.

### 3.3 Brain
An OpenAI-compatible streaming chat completion with tools, thinking disabled
(`chat_template_kwargs.enable_thinking = false`), static system prompt first
so the server's prefix cache covers it, and the transcript (sized to hold a whole
meeting). With a main agent connected, the system prompt *is* that agent: its own identity
and team memory from `GET /api/meeting/briefing`, plus meeting rules; the local
persona file is only the fallback.

**The persona can only act through tools:**

| Tool | Effect |
|---|---|
| `speak(text, emotion?)` | The only way to make sound. Arguments are parsed **while they stream**, and complete sentences go to TTS before the call finishes. `{cues}` in the text (a trick or emotion name) fire in order as the words before them are heard; back-to-back tricks queue |
| `stay_silent()` | Explicit "I heard it, no reply" (helps models that must call something) |
| `delegate(task)` | Hand work to the main agent. Returns at once; the result arrives later as an event the brain can report on |
| `leave_meeting(reason)` | Leave when a participant asks |

**Two kinds of turn.** An *addressed* turn (the gate said someone is talking
to the persona) offers the tools above; there is no silent emote, because models
used one to dodge answering. A *listening* turn follows the meeting when nobody
is talking to it: after new lines and a 3 s pause (at most every
`brain.listen_min_gap_s`), at normal queue priority, with only `stay_silent`,
`express(emotion?, trick?)` and `delegate`. It cannot speak, so it can quietly
start background work ("someone asked why login times out" → the main agent looks into
it). Finished work is held until a pause, then reported only if useful; either
way the findings stay in the brain's notes for when someone asks.

Plain text outside tool calls is **dropped** and logged at debug level. A model
glitch therefore cannot make the persona speak. A new turn that arrives while
the brain is still generating cancels the generation and restarts with fresh
context, unless audio is already playing.

### 3.4 Voice
`Synthesizer` protocol: `stream(text, style) -> AsyncIterator[PcmChunk]`
against an OpenAI-compatible `/v1/audio/speech` endpoint with PCM streaming.
One fixed voice per persona (a designed voice, never a real person's). The
emotion of a `speak` call becomes the TTS style instruction, so face and voice
agree.

**Barge-in:** if someone else talks over the persona for 0.7 s of actual
speech (measured in stream time, so delivery jitter does not matter), the core
flushes the adapter's audio and cancels the rest of the reply. The persona is
shy; it yields.

## 4. Avatar

### 4.1 State model: nothing can get stuck
The avatar has three layers. **The LLM never owns the base layer.**

| Layer | Values | Owner | Ends by |
|---|---|---|---|
| **Base state** | `idle`, `listening`, `thinking`, `speaking` | Derived from the pipeline: playback active → speaking, brain/delegation pending → thinking, someone talking → listening, else idle | Pipeline facts changing |
| **Emotion** | `happy`, `sad`, `surprised`, `worried`, `laughing`, `curious`, … | LLM via `speak` | **Lease**: a TTL (default 6 s, capped) set by the controller. It expires unless renewed |
| **Trick** | `twirl`, `bounce`, `wiggle`, `sparkle`, … | LLM via `speak` | **One-shot**: fixed duration from the preset, then gone |

`AvatarController` (Python) computes a full **snapshot** on every change, plus
a heartbeat every 2 s: `{base, emotion, emotion_ttl_ms, trick, trick_seq}`.
Snapshots are idempotent, so a lost message cannot leave the avatar in a stale
state. The renderer enforces the same rules locally: emotion expiry from its
own clock, one-shot tricks, and a fallback to `idle`/neutral if no snapshot
arrives for 6 s. Two independent watchdogs, both converging to calm.

### 4.2 Rendering
`@cumulus/avatar` is a three.js renderer that is deterministic given
`(snapshot, audio level, time)`:

- **Look:** a round cloud body (blended spheres) with a glassy, translucent
  shader: a colored core under clear glass, a warm glow along the bottom, a
  fresnel rim, and a line-art face (glowing eyes and mouth, no brows). Colors
  come from named palettes (`palettes.ts`). It is tuned to render at ≥ 24 fps
  at 640×480 on CPU WebGL (SwiftShader). The bot host has no GPU.
- **Motion:** every animatable value (pose, size, squash/stretch, color
  shift, eye shape, mouth, glow, …) is driven by critically damped springs
  toward targets. Targets come from **presets**: data files describing each
  state, emotion and trick. Emotions speak mostly through the body: size,
  posture, color and the rhythm of the idle float. The float runs on
  accumulated phases with eased amplitudes, so changing state or emotion never
  makes the body jump. Adding an emotion means adding a preset.
- **Talking:** the voice's loudness (in-page `AnalyserNode`) widens the smile,
  brightens the glow and gives the body a soft bounce. The mouth never flaps:
  line art can't lip-sync without looking glitchy.
- **Status pill:** a small listening / thinking / speaking indicator drawn in
  the frame, so the state is readable even in a small video tile.

`web/apps/studio` is the design tool: pick states, emotions and tricks, scrub
time, tune presets live, and record the frames the bot would send.

## 5. Control plane

One HTTP server (FastAPI) bound to `127.0.0.1` by default:

- `POST /v1/sessions` `{platform, target, mode: meeting|resident, eagerness}` → join
- `GET /v1/sessions`, `GET /v1/sessions/{id}`, `PATCH …` (eagerness), `DELETE …` (leave)
- `GET|POST|DELETE /v1/schedules`: weekly entries `{days, time, tz, platform, target, policy}`
- `/mcp`: an MCP server (streamable HTTP) exposing the same operations as tools, so
  the main agent, and therefore the persona in team chat, can drive it ("join the scrum room").
- `GET /healthz`

All endpoints require `Authorization: Bearer <token>` (compared in constant
time). A missing token config refuses to start.

**Presence policy** per session:
- `join_grace`: with a scheduled join into an empty room, wait this long for the first person.
- `empty_grace`: after the last person leaves, leave after this long (default 2 min).
- `max_duration`: hard stop (meeting mode only).
- **Resident mode:** stays indefinitely and never auto-leaves. Hearing only
  spends GPU when VAD detects speech, so an empty room is nearly free.
- Kicked, logged out or disconnected → the session reports why, and retries per
  policy with backoff (resident mode) or ends.

### Control panel

`web/apps/panel` is a small page for the operator during a live meeting, served by the control
plane at `/panel/`. It lists the configured rooms (with a filter box) and joins one, and shows each
live session with a large "Stop talking" button (Escape stops every session), mute, eagerness,
leave, the live transcript and the gate's recent decisions. It is plain TypeScript with no UI
framework; everything from the API is rendered as text, never as markup.

The static files are the only thing served without a token: `GET`/`HEAD` under `/panel`, and only
when a build exists. They contain no data. The page reads the token from the URL fragment
(`cumulus panel-url` prints the link), keeps it in `sessionStorage` for the tab, removes it from the
address bar, and sends it as the bearer token on every API call. A missing build only logs a
warning. Behind a reverse proxy, publish `/panel/` and `/v1/` under the same prefix: the page
finds the API at `../v1/`.

## 6. Link to the main agent

The meeting service is a separate project from the agent it works for. Two
seams, no shared code:

1. **Main agent → service:** the agent mounts the service's `/mcp` as one more
   MCP server (configuration only).
2. **Service → main agent:** the `AgentLink` protocol: `briefing()` (the
   persona's identity and team knowledge, at session start), `delegate(task,
   context) -> ticket` with an async result callback, and `post_notes()` for a
   meeting's transcript and summary. The HTTP shape a main agent implements is
   in `docs/integration/main-agent.md`.
   Without one configured, `NullAgentLink` makes `delegate` answer honestly.

Meeting content is **public context** for the main agent. The service never
asks for private (1:1) memory, and delegated tasks carry
`requested_by: <display name> (unverified)`.

## 7. Configuration

`~/.config/cumulus/config.yaml`, then environment variables
(`CUMULUS_…`), then secrets from `~/.config/cumulus/secrets.env` (mode 0600,
loaded only by `cumulus.config.secrets`). The persona (name, wake words,
personality prompt, voice id, default eagerness) is a separate file, so the same
deployment can host different personas.

## 8. Code map

```
src/cumulus/
  app.py            composition root: builds everything, owns lifetimes
  config/           settings models, secrets loader
  core/             clock, events, logging helpers, bounded queues
  protocol/         bridge message models (mirrors web/packages/protocol)
  audio/            PCM types, VAD, segmenter, resampling
  hearing/          Transcriber protocol + clients, end-of-turn, speaker fusion
  gate/             addressee model, Decider protocol + clients, eagerness policy
  brain/            LLM client, tool schemas, streaming tool-call parser, prompt builder
  voice/            Synthesizer protocol + clients, sentence chunker
  avatar/           AvatarController (leases, watchdog), snapshot model
  adapters/         base contract; pagemessages (shared mapping); local/, browser/, mock/, tandem/
  session/          Session (wires one pipeline), presence policy, SessionManager
  control/          HTTP API, MCP server, auth, scheduler
  agentlink/        AgentLink protocol, the HTTP client for a main agent, NullAgentLink
  testing/          fakes (adapter, ASR, LLM, link) reusable by adapter authors
  models.py         hash-verified fetch of pinned model files
  cli.py            init · check · serve · talk · join · models fetch
web/
  packages/protocol   message types + validators (shared with Python via fixtures)
  packages/avatar     three.js renderer, presets, spring system
  packages/inject     in-page bridge: devices, capture, playback, echo guard (bundled to one IIFE)
  apps/studio         avatar design tool
  apps/local-client   talk to the persona from your browser
  apps/panel          operator control panel, served by the control plane at /panel
  apps/mock-meeting   fake meeting app for contract tests
```
