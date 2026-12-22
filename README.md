# cumulus (working name)

**Bring an AI persona into your video meetings as a real participant.** It
joins on its own, appears as an animated 3D avatar, hears everyone live,
speaks in its own voice when it has something to say, and can hand real work
to a bigger agent.

![The avatar: idle, happy, thinking / surprised, sad, excited / shy, worried, speaking](docs/images/avatar-sheet.png)

![Tricks: rain, rainbow, zap / sleepy, determined, twirl](docs/images/avatar-tricks.png)

- **Any meeting app.** One adapter contract. Browser-based apps without an API are
  joined with a real headless Chromium and an injected media bridge, so no
  kernel modules and no virtual devices. Ships with a Tandem driver, a local
  "talk from your browser" client, and a mock meeting for tests.
- **Shy by design.** It speaks only through a `speak` tool (stray text is never
  heard), answers when addressed, and has a numeric eagerness dial. A
  decision model on the `/v1/systemone` protocol decides the gray zone.
- **An avatar that can't get stuck.** Base states (idle, listening, thinking,
  speaking) come from the pipeline, never from the LLM. Emotions are TTL
  leases and tricks are one-shot, with two independent watchdogs.
- **Self-hosted model stack.** Any OpenAI-compatible endpoints for the brain,
  speech-to-text and text-to-speech. Small ONNX models run on CPU.
- **Controllable.** HTTP API plus an MCP server (so your agent can say
  "join the scrum room"), weekly schedules, auto-leave when the room empties,
  or resident mode.

Status: early. See [`docs/WORKLOG.md`](docs/WORKLOG.md) for what works today
and what is still open.

## Quick start

Requirements: Python 3.12+, [uv](https://docs.astral.sh/uv/), Node 22+ with
pnpm, Google Chrome or Chromium, and OpenAI-compatible endpoints for an LLM
(with tool calling) and speech-to-text.

```bash
make setup          # Python and web dependencies (pinned)
make web-build      # avatar, injected bridge, local client, mock meeting
uv run cumulus init # writes ~/.config/cumulus/{config,persona}.yaml and a control token
```

Edit `~/.config/cumulus/config.yaml` (endpoints, models, platforms) and
`persona.yaml` (name, personality, team context). Put endpoint keys in
`~/.config/cumulus/secrets.env` (mode 0600). Then:

```bash
uv run cumulus models fetch   # hash-verified VAD model
uv run cumulus check          # validates config and secrets
uv run cumulus talk           # talk to the persona from your browser (prints a link)
uv run cumulus serve          # control plane + MCP + schedules
```

Run the meeting from a browser, including a big "Stop talking" button (Escape works too):

```bash
uv run cumulus panel-url      # prints http://<host>:<port>/panel/#token=...; open it
```

The link carries the control token in the fragment, so treat it like the token itself.

Join a meeting through the API (or the MCP tool `join_meeting`):

```bash
curl -s -X POST http://127.0.0.1:8765/v1/sessions \
  -H "Authorization: Bearer $CUMULUS_CONTROL_TOKEN" -H 'Content-Type: application/json' \
  -d '{"platform": "tandem", "url": "https://app.tandem.chat/...", "mode": "meeting"}'
```

## Run it as a container

```bash
docker build -t cumulus .
docker run --rm --shm-size=512m -p 127.0.0.1:8765:8765 \
  -v ~/.config/cumulus:/config:ro -v cumulus-state:/state cumulus serve
```

In the mounted config set `state_dir: /state`,
`browser: {executable: /usr/bin/chromium}` and `control: {bind: 0.0.0.0}`. The
last one is needed inside a container's network namespace, and it is safe
because the `-p 127.0.0.1:…` publish keeps the port on the host's loopback. The
image runs as a non-root user and needs no GPU.

## Documentation

| | |
|---|---|
| [ARCHITECTURE.md](ARCHITECTURE.md) | How the system fits together |
| [CONVENTIONS.md](CONVENTIONS.md) | The working contract for contributors, human or agent |
| [docs/SECURITY_MODEL.md](docs/SECURITY_MODEL.md) | Threat model and the rules that follow |
| [docs/decisions/](docs/decisions/) | Why things are the way they are, including what we rejected |
| [docs/integration/main-agent.md](docs/integration/main-agent.md) | Connecting a main agent (MCP + delegation API) |
| [docs/platforms/tandem.md](docs/platforms/tandem.md) | Setting up Tandem and capturing its selectors |
| [docs/guides/deploy.md](docs/guides/deploy.md) | Running it on a server, next to its main agent |
| [docs/benchmarks/](docs/benchmarks/) | Measured latency and render speed |
| [THIRD_PARTY.md](THIRD_PARTY.md) | Every dependency and model, with license obligations |

## Development

```bash
make check     # lint, format, types, tests (Python + TypeScript): green before every commit
make fmt
pnpm --dir web/apps/studio dev   # avatar studio: preview and tune every state, emotion and trick
```

Licensed under Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
