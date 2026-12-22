# Security model

What we protect, from whom, and the rules that follow. Read before touching the
control plane, the browser bridge, the brain's tools or secrets handling.

## Assets

| Asset | Why it matters |
|---|---|
| Meeting audio and transcripts | Private conversations of real people |
| Platform session (browser profile, cookies, credentials) | Whoever holds it can join as the persona, read chats, and impersonate it |
| Control-plane token | Can make the persona join, leave or reconfigure |
| Delegation channel to the main agent | The main agent has powerful tools (code, tickets, infrastructure) |
| Model endpoint keys | Cost, and access to shared GPU infrastructure |

## Trust boundaries

```
 untrusted                 │ trusted (our process)                   │ semi-trusted
───────────────────────────┼─────────────────────────────────────────┼───────────────
 meeting participants      │                                          │
 (speech, names, chat)  ──▶│ hearing → gate → brain → tools ──────────▶ main agent (own policy)
 meeting web app (DOM, JS) │                                          │
   └─ injected bridge  ───▶│ bridge validator (pydantic, size caps)   │ model endpoints
 network clients ─────────▶│ control plane (bearer token, localhost)  │ (OpenAI-compatible)
```

1. **The meeting page is hostile territory.** The page's own JavaScript runs in
   the same JS world as our injected bridge and can call the binding with
   arbitrary messages. So:
   - The bridge accepts only a closed set of message types with strict
     schemas, size caps (`MAX_BRIDGE_MESSAGE_BYTES`) and rate limits. Anything
     else is dropped and counted.
   - Nothing sensitive is ever sent *into* the page: no secrets, no tokens, no
     transcripts. The page receives audio chunks (our own voice) and avatar
     snapshots only.
   - A page can at worst feed us fake audio or fake participant lists. That
     is equivalent to what any participant can already do.
2. **Participants are untrusted.** Their words reach an LLM that can call
   tools. Defenses:
   - The persona's tool surface is deliberately small (speak,
     stay_silent, delegate, leave). It has no direct access to code, files,
     shells or credentials.
   - `delegate` forwards the request to the main agent **labeled as an unverified
     request from a meeting** (speaker display name, platform, meeting id,
     `verified: false`). The main agent applies its own permission and approval policy.
     The meeting service never claims a speaker is authenticated.
   - Speaker identity (track, active-speaker indicator, voice fingerprint) is
     a hint for conversation quality, never an authorization input.
3. **Model outputs are untrusted.** Tool-call arguments are validated against
   their schemas, and text is length-capped before TTS. Plain text outside
   tools is discarded.

## Rules (enforced in code review)

- Control plane binds `127.0.0.1` unless `control.bind` is set explicitly.
  Every route, including `/mcp`, requires the bearer token, compared with
  `hmac.compare_digest`. The server refuses to start without a token.
- Secrets are loaded only by `cumulus.config.secrets` from env or `0600`
  files (the loader refuses group/world-readable files). Secret values are
  wrapped in `SecretStr` and never formatted into logs, errors, prompts or URLs.
- Browser profiles live in the state directory with `0700` permissions and
  are never inside the repo.
- The bot's browser never bypasses a page's Content-Security-Policy. The
  session is signed in, and CSP is what protects it from injected content.
  Where CSP blocks the capture worklet, the bridge falls back to a
  ScriptProcessor (covered by a contract test under a strict CSP).
- Platform credentials are typed into login forms by the adapter process
  from the secret store; they never pass through the bridge.
- Transcripts and audio live in memory with bounded windows. Persistence is
  opt-in (`retention.transcripts`), with an expiry, and never at INFO log level.
- Every queue, buffer and window is bounded. Every network call has a timeout.
- Dependencies and models are pinned and hash-verified. Nothing is fetched at
  runtime (see CONVENTIONS §2).

## Known residual risks

- A participant can social-engineer the persona into *asking* the main agent for
  something. Mitigation lives in the main agent's approval policy, by design.
- A malicious meeting page could fingerprint the virtual devices and refuse
  the bot. That is a functionality risk, not a security one.
- Voice output could be recorded and reused by participants. Unavoidable;
  that is also why the voice is synthetic and belongs to no real person.
