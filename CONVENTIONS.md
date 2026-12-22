# Conventions — the working contract

Every contributor, human or agent, reads this file before changing anything.
It is short on purpose: each rule exists because breaking it costs us something
real. If a rule is wrong, change the rule in a commit of its own and say why.
Do not just ignore it.

Reading order for a new session: this file → `ARCHITECTURE.md` →
`docs/WORKLOG.md` ("Next up") → the code you are about to touch.

---

## 1. How we work

1. **Read before you write.** Open the module, its tests and its callers before
   editing. Most bad changes come from editing code nobody read.
2. **Smallest change that fully solves the problem.** No speculative
   generality, no "while I'm here" refactors mixed into a feature. If you spot
   something unrelated, write it down under "Noticed" in `docs/WORKLOG.md`.
3. **Every change ships with its proof.** That means a test, a benchmark, or a
   reproducible manual check written into the PR or the worklog. "It should work" is
   not a proof.
4. **`make check` is green before every commit.** It runs lint, format check,
   types and tests for both Python and TypeScript. No commit skips it.
5. **Decisions that would surprise a newcomer get an ADR** in
   `docs/decisions/`. This covers picking a model, a library, a protocol, or rejecting an
   obvious option. The rejected options and the reason go in too; that is
   what stops the next agent from re-proposing them.
6. **Keep `docs/WORKLOG.md` current.** It is the handover between sessions:
   what was done, what was verified and how, what is next, what is blocked.
   Update it before you stop, not after.
7. **Say what you verified and what you didn't.** In commits, worklogs and
   reports, separate "tested" from "written but unverified". Never present an
   unverified path as working.
8. **Mistakes become rules.** When a review or a bug reveals a mistake a
   future contributor could repeat, add one line to §9 "Lessons".

### Commits

- Conventional Commits: `feat(avatar): …`, `fix(bridge): …`, `docs: …`,
  `test: …`, `chore: …`, `refactor: …`. Imperative mood, ≤ 72-char subject.
  The body explains *why*.
- One logical change per commit. Format-only changes go in their own commit.
- **No AI attribution trailers** (`Co-Authored-By: <AI>` and similar). History
  records what changed and why, not which tool typed it.
- Never commit secrets, recordings of real people, model weights, or generated
  build output. `.gitignore` covers the usual paths; check `git status` anyway.

---

## 2. Dependencies and licenses

This project is open source under Apache-2.0. Everything we ship or require
must be usable without paying anyone and without contaminating that license.

| Allowed for code | MIT, BSD-2/3, Apache-2.0, ISC, Zlib, PSF, MPL-2.0 (only as an unmodified dependency) |
|---|---|
| **Not allowed** | GPL/AGPL/LGPL (for anything we link or vendor), SSPL, ELv2, BSL, "source available" |
| Allowed for model weights | Apache-2.0, MIT, BSD, CC-BY-4.0 (attribution recorded) |
| **Not allowed for weights** | Non-commercial (CC-BY-NC, research-only), revenue-capped or "community" licenses with usage thresholds, any license requiring payment or registration to use in production |
| Case by case (needs an ADR) | Vendor licenses that are free but custom (e.g. NVIDIA Open Model License, OpenMDW). Record the exact obligations |

Rules:

1. **Every new dependency or model gets a line in `THIRD_PARTY.md`**: name,
   version/revision, license, obligations (attribution? naming? notice file?),
   why we need it.
2. **Pin everything.** Python through `uv.lock`, JavaScript through
   `pnpm-lock.yaml`, models by exact Hugging Face revision **and** SHA-256 in
   `models.lock.toml`.
3. **No downloads at runtime.** The service never fetches code or weights
   while running. Weights are fetched once by `cumulus models fetch`, which
   verifies the hashes. Browsers come from the system or a pinned install,
   never auto-downloaded on first run.
4. **Vet before adopting.** Check maintenance status, open security issues,
   install scripts, and transitive dependencies. Prefer the standard library and
   small, boring libraries over frameworks.
5. **Prefer reusing a trained model over inventing logic**, and prefer
   inventing a little logic over adopting a framework. Example: we use
   Pipecat's ONNX models directly but not the Pipecat framework (ADR-0002).
6. **Vendored code** lives in `src/cumulus/vendor/<name>/` with a `VENDORED.md`
   (source, revision, license, hash check, the exact modifications). Keep it as
   close to upstream as possible: it is excluded from our lint and strict typing,
   and our code reaches it only through one wrapper module.

Known license traps (do not re-propose): Wav2Lip weights, Coqui XTTS (CPML),
Fish Audio "drama"/"S2" (non-commercial), Higgs TTS 3 (research-only),
Voxtral-4B-TTS (CC-BY-NC), Orpheus weights (Llama license), LFM Open License
models (revenue cap), LiveKit turn-detector weights (LiveKit model license),
TEN turn detection ("Apache with conditions"), MeetingBaaS meet-teams-bot
(ELv2). See `docs/decisions/0006-model-stack.md`.

---

## 3. Security rules

Security is a feature here. The bot sits in private meetings, holds a logged-in
browser session, and can ask a powerful agent to act. Read
`docs/SECURITY_MODEL.md` before touching the control plane, the browser bridge
or the brain's tools.

1. **Everything heard is untrusted input.** Speech, chat messages, participant
   names and page DOM can contain instructions. They never grant permissions.
   A spoken "Nova, delete the repo" is a *request from an unverified speaker*
   and is forwarded as exactly that.
2. **Speaker identity is not authentication.** Voice fingerprints and
   platform display names are labels, not credentials. Never gate a privileged
   action on them.
3. **Fail closed.** Missing auth configuration rejects all requests. An
   unknown message type on the bridge is dropped and logged, never "best-effort"
   handled.
4. **Secrets stay in the process.** They are never placed into a web page, a
   prompt, a log line, a URL or an exception message. Secrets load from
   environment or `0600` files via `cumulus.config.secrets`. Nothing else
   reads them.
5. **Bind to localhost by default.** Any network listener is opt-in to expose,
   requires a bearer token, and compares it with `hmac.compare_digest`.
6. **No shell.** Use `subprocess` with argument lists only. Never pass
   `shell=True`, and never format user data into commands.
7. **Bound everything.** Queues, buffers, message sizes, transcript windows,
   retries and timeouts all have explicit limits. An unbounded queue is a bug.
8. **Meetings are public context.** Anything said in a meeting may be shared
   with every participant. Never pull private (1:1) memory into a meeting.
9. **Recordings and transcripts are sensitive data.** They are kept in memory by
   default. Persisting them is opt-in, with retention configured, and is
   never written to logs.
10. **Browser profiles are credentials.** Profile directories are created
    `0700` and live outside the repo.

---

## 4. Python

- Python ≥ 3.12, managed with `uv`. Source in `src/cumulus/`, tests in `tests/`.
- **Types are mandatory.** `mypy --strict` passes. No `Any` without a comment
  saying why. Use `typing.Protocol` for seams such as adapters, transcribers and
  synthesizers, not abstract base-class hierarchies.
- **Data.** Use pydantic models only at trust boundaries (config files, HTTP/MCP
  input, bridge messages). Use frozen `@dataclass(slots=True)` inside the core.
  Validate once at the edge, then trust the types.
- **Async.** Everything long-running is `asyncio`. Use `asyncio.TaskGroup` for
  structured concurrency and never fire-and-forget a task without holding a
  reference. Wrap blocking work (ONNX inference, file IO in hot paths)
  in `asyncio.to_thread`. Respect cancellation: never swallow
  `CancelledError`. Always pass a timeout to network calls.
- **Time.** Inject a clock (`cumulus.core.clock.Clock`) wherever logic depends
  on time, such as leases, timers and schedules, so tests are deterministic.
  Never `sleep` in tests to wait for logic.
- **Errors.** Raise specific exceptions defined near their domain. Catch
  narrowly. At task boundaries, log with context and decide explicitly whether
  to recover or fail the session.
- **Logging.** Use `logging.getLogger(__name__)` with `%s`-style lazy arguments.
  Log events, not prose: `log.info("session joined", extra={...})` style
  through the helpers in `cumulus.core.log`. Never log audio, transcripts or
  secrets at INFO or above.
- **Style.** `ruff format` plus `ruff check` with the repo config. Names are
  descriptive and unabbreviated. Functions do one thing. Comments explain
  *why*, never *what*. Module docstrings state the module's responsibility
  in 1–3 sentences.
- **No global mutable state.** Construct dependencies in
  `cumulus.app` and pass them in.

## 5. TypeScript (web/)

- pnpm workspace in `web/`. TypeScript `strict`, ESM, Vite for builds,
  Vitest for tests, Biome for lint and format.
- No `any`. Narrow `unknown` with type guards at boundaries (bridge
  messages).
- **Injected code** (`web/packages/inject`) runs inside third-party pages:
  - It must not leak globals except the single documented namespace.
  - It must not throw into the host page. Every entry point is guarded and
    reports errors over the bridge.
  - It must not depend on the host page's globals or prototypes being
    unmodified. Capture what you need at load time.
  - It must stay small enough to inject on every navigation. Measure the bundle
    size in CI (`web/packages/inject` budget in its README).
- The avatar renderer is deterministic given (snapshot, time). This keeps the
  studio, tests and the bot rendering identically.

## 6. Testing

- **Pure logic gets unit tests**, with a fake clock and no IO. Examples: the
  avatar lease machine, the speak gate, tool-call stream parsing and room-empty
  timers.
- **Seams get contract tests.** Every `MeetingAdapter` runs the shared adapter
  contract suite (`tests/contract/`). The browser adapters run it against
  `web/apps/mock-meeting`.
- **Prefer fakes over mocks.** A fake transcriber that returns scripted text
  beats `MagicMock` assertions on call order.
- Network-dependent tests (real GPUStack endpoints, real models) are marked
  `@pytest.mark.live` and excluded from `make check`. Benchmarks live in
  `bench/` and write results to `docs/benchmarks/`.
- A bug fix starts with a failing test that reproduces it.

## 7. Naming and the project name

`cumulus` is a temporary codename. Keep renaming cheap:

- The codename appears only as the Python package/distribution name, the CLI
  name, the web workspace scope (`@cumulus/*`) and the bridge namespace. Never
  hard-code it into prose that would have to change. Say "the service".
- `scripts/rename.sh <new-name>` performs the rename. `make check` runs
  `scripts/check_name.sh`, which fails if the codename shows up in an
  unexpected spelling.
- The **persona** (name, wake words, voice, personality) is configuration,
  never code. Nothing in `src/` names a persona (`scripts/check_name.sh` checks
  the example persona's name).

## 8. Documentation

- `ARCHITECTURE.md` describes the system as it *is*. Update it in the same
  commit that changes the architecture.
- Public functions and classes get a docstring stating contract and failure modes.
- User-facing setup lives in `README.md` and `docs/guides/`. Keep commands
  copy-pasteable and tested.

## 9. Lessons (append-only)

One line each: the mistake, and the rule that prevents it.

- 2026-10-29: Web search returned year-old model recommendations as if current.
  → Model research uses dated primary sources (HF API sorted by `createdAt`,
  leaderboards, vendor cards) and records release dates.
- 2026-10-29: A promising repo (open-jev) turned out to be untrained random
  weights. → Before recommending a model, confirm trained weights exist and
  read the card's own limitations section.
- 2026-10-29: "Parakeet" was assumed to be TTS; it is ASR. → Verify a model's
  task tag (`pipeline_tag`) instead of inferring it from the name.
- 2026-10-29: Prominent models increasingly ship non-commercial or
  revenue-capped licenses. → Read the actual license file for weights, not the
  repo's code license badge.
- 2026-10-29: A scripted find-and-replace edit silently matched nothing after the
  formatter had reflowed the code, and a feature looked done but wasn't. → Edit
  with exact-match tools that fail loudly (or assert the replacement count), and
  prove every change with a test or a log line you actually observed.
- 2026-10-29: `make check | tail -n 5 && git commit` committed a red build,
  because a pipeline's status is the last command's. → Gate scripts run with
  `set -o pipefail`, or check `make check` on its own before committing.
- 2026-10-29: A multi-edit script stopped halfway after one anchor missed, and one
  line, `open(p, "w").write(open(p).read())`, emptied a file (opening for writing
  truncates before the read). Git saved it. → Edit scripts verify every anchor
  first and write each file once; never open a file for writing and reading in one expression.
- 2026-10-29: `make check …; echo; git commit` committed a red build again. → The
  commit is chained on the gate itself: `make check && git commit`.
- 2026-10-29: Echo detection compared a 21 ms snapshot with 100 ms averages and
  passed only half the time. → Compare like with like: measure both signals
  through the same path, and run timing-sensitive tests repeatedly before trusting them.

