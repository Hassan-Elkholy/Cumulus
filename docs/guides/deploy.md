# Deploying

The service runs best on the same host as its main agent (if you use one): the
two talk over localhost, and nothing new is exposed. It needs outbound HTTPS to
the model endpoints and to the meeting app. No GPU.

## 1. The main agent (optional)

Without one, the persona runs from `persona.yaml` and can't hand work off. With
one, the agent implements the endpoints in `docs/integration/main-agent.md`.
Generate two random tokens (`openssl rand -hex 32`, twice): the agent accepts
the first from this service and sends the second back with results. In the agent's
own config that could look like:

```yaml
meeting:
  inbound_token: "<token A>"              # = CUMULUS_AGENT_TOKEN here
  callback_token: "<token B>"             # = CUMULUS_AGENT_CALLBACK_TOKEN here
  allowed_bases: [http://127.0.0.1:8765]  # this service's control plane
  notes_channels: [standup]               # where meeting notes may be posted
```

Check with `curl -s -H "Authorization: Bearer <token A>" <agent>/api/meeting/briefing`:
it shows the agent's identity; a 404 means the agent's side isn't configured.

## 2. This service

Container (recommended; Chromium included):

```bash
docker build -t cumulus .
docker volume create cumulus-state
# config dir: config.yaml, persona.yaml, secrets.env (see below)
docker run --rm -v ~/.config/cumulus:/config:ro -v cumulus-state:/state cumulus models fetch
docker run -d --name cumulus --restart unless-stopped --shm-size=512m --network host \
  -v ~/.config/cumulus:/config:ro -v cumulus-state:/state cumulus serve
```

`--network host` lets the container reach the main agent on 127.0.0.1 and the agent reach it
back; the control plane still binds 127.0.0.1 only. In the mounted
`config.yaml` set `state_dir: /state`, `models.local.directory: /state/models`
and `browser: {executable: /usr/bin/chromium}`.

Without a container: `uv sync && make web-build && uv run cumulus models fetch`,
then run `uv run cumulus serve` under the systemd unit in
`deploy/systemd/cumulus.service`.

**Without Docker or sudo** (e.g. on a VM shared with the main agent): copy the
checkout including the built `web/**/dist` (no Node needed on the host) and a
`uv` binary to `~/.local/bin`; `uv sync --frozen --no-dev` brings Python 3.12;
`.venv/bin/playwright install chromium` and point `browser.executable` at
`~/.cache/ms-playwright/chromium-<n>/chrome-linux64/chrome` (Chromium's system
libraries may already be there if something else on the host runs Chromium). Copy `~/.local/share/cumulus/models`
and the signed-in Tandem profile. Run `cumulus serve` in a tmux session; a user
crontab `@reboot` entry restarts it after a reboot. On a 4-vCPU VM shared
with the main agent, the avatar renders at 24 fps and all browser contract tests pass.

### Config

Start from `config/example.config.yaml` and `config/example.persona.yaml`
(`cumulus init` writes both and a control token). Then:

```yaml
endpoints:
  gpu: {base_url: https://<gpustack>/v1, api_key_secret: GPUSTACK_API_KEY}
models:
  brain: {endpoint: gpu, model: qwen3.8-flash-next-fp8, priority: -10}
  stt:   {endpoint: gpu, model: parakeet-ultra}
  tts:   {kind: http, endpoint: gpu, model: cumulus-tts, voice: sky}
  local: {vad: silero, addressee: audience, turn_detector: smart_turn}
agent:
  base_url: http://127.0.0.1:5001          # the main agent (optional)
  callback_base_url: http://127.0.0.1:8765 # this service, as the agent reaches it
rooms:
  - {name: Daily scrum, platform: tandem, url: "https://app.tandem.chat/..."}
```

`secrets.env` (mode 0600):

```
CUMULUS_CONTROL_TOKEN=...              # written by cumulus init
GPUSTACK_API_KEY=...
TANDEM_USERNAME=...                    # the bot's own Tandem seat
TANDEM_PASSWORD=...
CUMULUS_AGENT_TOKEN=<token A>
CUMULUS_AGENT_CALLBACK_TOKEN=<token B>
```

`brain.priority` only works because the Qwen model runs vLLM with
`--scheduling-policy priority`; only this service sends a priority, and only
for turns where someone is talking to it (background turns never do).

## 3. Operating it

- **Panel:** `ssh -L 8765:127.0.0.1:8765 <server>`, then on the server
  `cumulus panel-url` (in the container: `docker exec cumulus cumulus panel-url`)
  and open the printed link locally. The link contains the control token.
- **Emergency:** the panel's red **Stop talking** (or Escape) drops the current
  reply; **Mute** keeps it listening but silent; **Leave** ends the session.
  The same exist as MCP tools (`stop_talking`, `set_muted`, `leave_meeting`)
  and as `POST /v1/sessions/{id}/hush`, `PATCH … {"muted": true}`, `DELETE …`.
- **Checks:** `cumulus check` (config), `curl 127.0.0.1:8765/healthz`, and
  `scripts/e2e-agent/` for the main-agent contract.
- **Privacy:** keep `diagnostics.decision_log` at `off` (or `evidence`) in
  production; `full` stores meeting audio and text.
