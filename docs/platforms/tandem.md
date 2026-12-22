# Tandem

Tandem (tandem.chat) has no public API. It has a full web client (including a
guest mode for meeting links), so the bot joins it with the generic browser
adapter and a small driver (`src/cumulus/adapters/tandem/driver.py`).

**Status (2026-11-01):** captured from the real web app (tandem.chat/app/web) with
the bot's account, headless: the saved sign-in works without a screen; joining
works (open the room from the sidebar by name, then "Join" in its panel); leaving
works ("Leave Room"). Names come from the call tiles (`participant_name`, a
styled-component class: re-capture if Tandem redeploys). **Not captured yet:** the
speaking indicator, so transcripts label people "Someone" (name, follow-up and
one-on-one rules still work). Not yet run end to end with the media bridge.

**Rooms are targeted by name:** `https://tandem.chat/app/web?room=<room name>`.
A team table has no name: `https://tandem.chat/app/web?table` starts a new one
("Hang out at a table") and sits down at it, e.g. as the persona's `home`.
The account's display name is what people see and how the persona recognizes
itself in the participant list, so name the account after the persona.

## 1. Account

Give the persona its own Tandem seat, with email and password login. (Google
SSO resists automation; guest mode needs someone to admit the bot every time.)
Put the credentials in `~/.config/cumulus/secrets.env`:

```
TANDEM_USERNAME=sky@yourcompany.com
TANDEM_PASSWORD=...
```

The browser profile (cookies) lives in `state_dir/profiles/tandem` with mode
0700. After the first login it usually stays signed in.

## 2. Capture the real selectors (about 15 minutes, once)

Run the capture helper. It opens a visible browser at the room link. Sign in,
join the room, and press Enter in the terminal at each step it asks for.

```bash
uv run python scripts/capture_dom.py https://app.tandem.chat/<your-room-link>
```

It writes `tandem-dom-<step>.json` files listing buttons, inputs and elements
with ARIA labels, test ids and text. From those, pick stable selectors for:

| Setting | What it must match |
|---|---|
| `login_email`, `login_password`, `login_submit` | the sign-in form (one page, or email first and password on a second step: both work) |
| `join_call` | the button that enters the call from the room screen |
| `leave_call` | the leave/hang-up button, **only present while in the call** (used to detect being in a call) |
| `participant_name` | one element per other participant, whose text is their name |
| `speaking_participant` | the same names, but only for people currently marked as speaking |

Put them in `config.yaml`. No code change is needed:

```yaml
platforms:
  tandem:
    allowed_hosts: ["tandem.chat", "*.tandem.chat"]
    username_secret: TANDEM_USERNAME
    password_secret: TANDEM_PASSWORD
    selectors:
      leave_call: 'button[aria-label="Leave call"]'
      participant_name: '[data-testid="tile-name"]'
```

Unknown selector names are rejected at startup, so typos fail loudly.

### Signing in for a server without a screen

The capture helper uses the bot's own browser profile
(`~/.local/state/cumulus/profiles/tandem`), so signing in during the capture
signs the bot in. The session lives in that folder. Copy it to the server and
the headless bot starts signed in, codes and all:

```bash
rsync -a ~/.local/state/cumulus/profiles/tandem/ <server>:<state_dir>/profiles/tandem/
# Docker: copy it into the cumulus-state volume at /state/profiles/tandem, owned by uid 10001
```

If the session expires later, repeat the capture's sign-in step on the laptop
and copy again.

## 3. First supervised join

```bash
uv run cumulus join --platform tandem --url https://app.tandem.chat/<room> --eagerness 0
```

Watch the logs. `joined meeting` means the leave button appeared. The avatar
should show up as the persona's camera, and saying its name should get an
answer. If joining fails, the error says which step did not find its element.

## Known unknowns

- Whether Tandem uses one audio track per participant (best case: speakers
  come pre-separated) or a mixed track. The bridge handles both; speaker names
  then come from the speaking indicator, learned over a few turns.
- Whether Tandem probes devices in ways that reject virtual ones. The bridge
  exposes a "Virtual Camera" and "Virtual Microphone" through standard APIs.
- Tandem's terms of service on automated participants: read them before use.
