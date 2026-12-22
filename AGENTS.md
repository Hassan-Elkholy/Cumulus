# Agent instructions

You are working on an open-source service that brings an AI persona into video
meetings (see `README.md`). Before doing anything:

1. Read `CONVENTIONS.md` completely. It is the working contract. Follow it.
2. Read `ARCHITECTURE.md` for how the system fits together.
3. Read `docs/WORKLOG.md`. "Next up" says what to work on; "Blocked" says what not to retry.
4. Read `docs/SECURITY_MODEL.md` before touching the control plane, the browser
   bridge, the brain's tools or anything that handles secrets.
5. Check `docs/decisions/` before proposing a model, library or design change.
   If a decision record already rejected your idea, do not re-propose it
   without new evidence.

Commands: `make setup` (once), `make check` (before every commit), `make fmt`.
Never commit with a red `make check`. Never add AI attribution trailers to commits.
When you finish a unit of work, update `docs/WORKLOG.md` before you stop.
