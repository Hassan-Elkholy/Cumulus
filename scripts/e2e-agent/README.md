# cumulus ↔ a main agent over real HTTP

Checks an agent's implementation of the contract in
`docs/integration/main-agent.md` (`/api/meeting/briefing`, `/delegate`, `/notes`)
with real processes, real tokens and real callbacks. Bring your own agent, or a
stub of it, on port 5099; cumulus uses port 8766. Both must be free.

The agent accepts the token `e2e-in`, calls back with `e2e-cb`, and allows
`http://127.0.0.1:8766` as a callback base. `GET /__posted` returns what it
posted to chat, as JSON. The expected replies are in
`cumulus_e2e.py`. With the agent running:

```bash
uv run python scripts/e2e-agent/cumulus_e2e.py "$(mktemp -d)"
```

Expected last line: `E2E PASSED`.
