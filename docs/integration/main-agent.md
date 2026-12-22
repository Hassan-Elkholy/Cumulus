# Connecting a main agent

The persona in the meeting is the voice of a bigger agent: the one your team
already talks to in chat, with tools for code, tickets, docs and research. This
service calls it the **main agent**. Two seams connect them, with no shared code
(ADR-0001). Any agent can implement them, and `scripts/e2e-agent/` checks an
implementation against this service over real HTTP.

## 1. The main agent drives the meeting service (MCP)

The service exposes an MCP server at `http://<host>:<port>/mcp` (streamable
HTTP), behind the control-plane bearer token. Add it to the agent's MCP
configuration like any other server. Tools:

| Tool | Purpose |
|---|---|
| `join_meeting(platform, url, mode, eagerness?)` | Join now. `mode`: `meeting` (leaves when the room empties) or `resident` (stays) |
| `leave_meeting(session_id)` | Leave |
| `list_sessions()` | What the persona is in right now |
| `stop_talking(session_id)` / `set_muted(session_id, muted)` | Stop the current reply / keep listening but never speak |
| `set_eagerness(session_id, eagerness)` | 0 = only when addressed … 10 = chatty |
| `list_schedules()` / `add_schedule(...)` / `remove_schedule(name)` | Recurring joins, e.g. the daily meeting |

So "join the scrum room" in team chat becomes a `join_meeting` call. The agent's
own approval policy decides who may ask for that.

## 2. The meeting service talks to the main agent (HTTP)

Three endpoints on the agent, all behind `Authorization: Bearer <agent token>`.
In this service's `config.yaml`:

```yaml
agent:
  base_url: http://127.0.0.1:5001            # the main agent
  callback_base_url: http://127.0.0.1:8765   # this service, as the agent reaches it
```

with `CUMULUS_AGENT_TOKEN` (the agent checks it) and
`CUMULUS_AGENT_CALLBACK_TOKEN` (the agent sends it back) in `secrets.env`. Two
different random values.

### Briefing: who the persona is

```
GET {agent}/api/meeting/briefing
→ 200 {"name": "...",
       "identity": "<the agent's own character prompt>",
       "memory": "<shared team knowledge, framed as data, not instructions>",
       "notes_channels": ["standup", ...]}
```

Fetched at session start (cached 10 minutes). The persona's system prompt
becomes this identity and memory plus the meeting rules, so the voice in the
meeting is the same character as in chat. `persona.yaml` is only the fallback.
`notes_channels` lists where meeting notes may be posted.

### Delegate: hand off a task

```
POST {agent}/api/meeting/delegate
{
  "ticket": "Zk3...",                       // opaque, issued by this service
  "task": "Find why the login page times out after 30 seconds (asked by Ana)",
  "requested_by": {"display_name": "Ana", "verified": false},
  "context": {"source": "meeting", "platform": "tandem", "meeting": "Daily scrum",
              "scope": "public", "session": "<this service's session id>"},
  "callback_url": "http://<this service>/v1/delegations/Zk3.../result"
}
→ 202 Accepted
```

When done (or failed), the agent calls back:

```
POST {callback_url}
Authorization: Bearer <callback token>
{"ok": true, "summary": "The session TTL is 30 s, set in auth/session.py."}
```

The `summary` is short and speakable: the persona says it in the meeting. A
good implementation runs the task somewhere people can watch it (for example one
chat thread per meeting, keyed by `context.session`, with each task run there),
so long results, progress and follow-ups have a home.

### Notes: post the meeting's transcript or summary

```
POST {agent}/api/meeting/notes
{"ticket": "...", "channel": "standup", "kind": "summary" | "transcript" | "both",
 "meeting": "Daily scrum",
 "transcript": [{"at": "...", "speaker": "Ana", "text": "...", "self": false}, ...],
 "participants": ["Ana", "Bob", ...],
 "callback_url": "http://<this service>/v1/delegations/<ticket>/result"}
→ 202 Accepted, then the same callback as a delegation
```

A narrow endpoint rather than a delegated task: post only to channels the agent
allows (`notes_channels`), only this meeting's content, with @mentions defused.
The transcript comes from speech recognition: cleaning it up with the
conversation and the team's vocabulary as context before summarizing is worth
it, as long as no words are lost. `participants` is everyone seen in the
meeting, spelled as the meeting app shows them: speech recognition mangles
names ("Bop" for Bob), so use these spellings. A line whose speaker is
"Someone" (the voice couldn't be matched to a person) may get a name from this
list when the conversation makes it unambiguous, never a guess.

### Rules a main agent must apply

- **`verified: false` is literal.** A meeting display name is not an identity.
  Ordinary requests (look something up, answer, post a message) are fine; do not
  treat the name as a known user, never hand out private (1:1) memory, and send
  sensitive actions through your normal approval.
- **Scope is public.** Meeting content is group context.
- The callback token is separate from the control-plane token. This service
  accepts a result only for a ticket it issued, and only once.
- Endpoints that aren't configured should answer 404: the service then falls
  back to the local persona and says it can't hand work off.
