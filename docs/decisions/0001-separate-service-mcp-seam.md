# 0001. A separate service, linked to its main agent through MCP and a delegation API
Status: accepted
Date: 2026-10-29

## Context
The meeting persona must be controllable from team chat through an existing
assistant (the "main agent") and must use it for real work. It also has to be open source
on its own, and support platforms the main agent knows nothing about.

## Decision
A standalone service with its own repo. Main agent → service is the service's MCP
server (`/mcp`), mounted in the agent by configuration. Service → agent is a small
`SkyLink` API (delegate a task, receive the result asynchronously, fetch persona
context), specified in `docs/integration/main-agent.md`.

## Rejected
- **A plugin/extension of the agent.** It couples release cycles, drags the agent's
  dependencies into an open-source project, and puts a browser farm inside the
  chat assistant's process.
- **Sharing a database or code.** Two projects, one seam each way, nothing else.

## Consequences
Either side can be replaced. The agent needs a few endpoints for delegation; until
then `NullSkyLink` makes delegation degrade honestly.
