# Worklog

The handover between working sessions. Newest first. Each entry: what was done,
how it was verified, what is next. Keep "Next up" accurate: it is what the next
session reads first. Deployment-specific notes belong in your own deployment's
records, not here.

## Next up
1. Tandem selectors from a real call, read through `GET /v1/sessions/{id}/probe`:
   - the mic control (remote mute, see `mic_label`);
   - the speaking indicator (speaker names);
   - the incoming-call dialog (`accept_call`).
2. Rules for when to raise the hand and when to speak, from a few meetings of timing
   data (`scripts/turn_report.py`).
3. `browser.hide_incoming_video`: measure the CPU with it on, in a busy call.
4. Several meetings at once: one browser profile per session.

## 2026-11 decision model in the live path, raised hand, prepared topics
- **Decision model (ADR-0007), measured on real meetings**
  (docs/research/decider-bakeoff.md):
  - the brain model, asked for one token, beats four dedicated 4B decision models;
  - `LogprobDecider` + `FallbackDecider` (brain first, a small model when it is slow);
  - per line, the decider answers four questions:
    - is it English (if not, it is dropped);
    - is it a goodbye;
    - when said over the voice: backchannel (keep talking), aimed at the persona
      (yield and answer) or side talk;
    - should it answer an unnamed line (0.85 needed in a group).
- **A bare name is a summons:** always answered, and the next line is the ask.
- **Remote mute:** the page reports whether the mic is live; when someone in the call
  mutes it, it comes back only when called by name. Panel: "Unmute in call".
- **Raised hand:** in a group, unasked results put the avatar in a new "raised"
  state instead of making it talk; it says them when invited, point first.
- **Prepared topics:** listening turns keep at most three things it could add, used
  when asked "anything to add?".
- **Meeting tasks carry a time budget** (90 s; "take your time" lifts it); the main
  agent shows its model the clock.
- **Timing capture for turn-taking**, and `scripts/turn_report.py`.
- **Navigator:** never clicks inside the people list, refuses goals that point
  ("here", "my call"), and no Escape right after a search.
- **Other:**
  - trick sounds, synthesized in the page;
  - `browser.hide_incoming_video` (off);
  - `stt.hints`;
  - a read-only page probe for selectors.
- **Speech-to-text:** stays on Parakeet (docs/research/stt-compare.md).
- **Verified:** `make check` (500+ tests, web included). Not yet in a real call.

## 2026-11 panel history and notes progress
- Panel: History rows show date and duration and "<persona> spoke N times"; notes
  posting shows Posting, Posted or Failed (live card and History, kept with the
  archived meeting); a banner with "Unmute in call" when someone muted the mic.
- Status gained `persona`, `ended_at` and `notes`. Duration is join to leave
  (`started_at` to `ended_at`); meetings archived before this show no duration.
- Verified: `make check`. Not verified in a real call or a browser.

## 2026-11 (first public version)
- Avatar, voice, hearing, gate, brain with listening turns, cues for tricks, the
  control plane and panel, the Tandem and local adapters, and the main-agent link
  (briefing, delegation, meeting notes). See ARCHITECTURE.md.
- Verified: `make check` (Python and web suites, browser contract tests), the
  main-agent contract harness in scripts/e2e-agent/, and live use in real meetings.
