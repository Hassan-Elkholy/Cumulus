"""Service configuration: a YAML file validated at startup, then trusted.

Secrets never appear here. Settings only name the secret (e.g.
`api_key_secret: GPUSTACK_API_KEY`), and `cumulus.config.secrets` resolves it.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, HttpUrl, field_validator, model_validator

from cumulus.protocol.catalog import load_catalog

DEFAULT_CONFIG_DIR = Path("~/.config/cumulus").expanduser()


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class EndpointSettings(_Strict):
    """An OpenAI-compatible HTTP endpoint."""

    base_url: HttpUrl
    api_key_secret: str | None = None
    timeout_s: Annotated[float, Field(gt=0, le=120)] = 20.0


class BrainOption(_Strict):
    """Another model the brain can be switched to (panel, PATCH /v1/brain, or
    `brain.use`). Same endpoint; unset fields keep the main brain's values, except
    `priority`, which only servers with priority scheduling accept."""

    model: str
    temperature: Annotated[float, Field(ge=0, le=2)] | None = None
    max_tokens: Annotated[int, Field(gt=0, le=2000)] | None = None
    disable_thinking: bool | None = None
    priority: int | None = None
    # Merged into each request, e.g. {"chat_template_kwargs": {"reasoning_effort": "low"}}.
    extra_body: dict[str, Any] = {}


class BrainSettings(_Strict):
    endpoint: str
    model: str
    temperature: Annotated[float, Field(ge=0, le=2)] = 0.6
    max_tokens: Annotated[int, Field(gt=0, le=2000)] = 400
    disable_thinking: bool = True
    # vLLM request priority (lower runs earlier). Only set when the server runs
    # with --scheduling-policy priority: other servers reject non-zero values.
    priority: int | None = None
    transcript_window: Annotated[int, Field(gt=1, le=2000)] = 600  # lines; ~a whole meeting
    # Follow the meeting when nobody talks to the persona: it may quietly delegate
    # or react, never speak. At most one such turn per listen_min_gap_s.
    # Someone is waiting and no words yet after this long: say a short "let me
    # think" (persona.phrases.thinking). 0: off.
    filler_after_s: Annotated[float, Field(ge=0, le=15)] = 4.0
    listen: bool = True
    listen_min_gap_s: Annotated[float, Field(ge=5, le=600)] = 20.0
    # Speak up unasked while following the meeting (eagerness 2+). Off: it annoyed
    # people when it was wrong; it comes back with the thinker.
    chime_in: bool = False
    # Topics it prepared while listening also raise its hand (in a group). Off: they
    # are only used when someone asks "anything to add?".
    topics_raise_hand: bool = False
    # A task handed to the main agent from a meeting has this long (someone is
    # waiting); "take your time" lifts it. The main agent shows its model the clock.
    task_budget_s: Annotated[float, Field(ge=10, le=1800)] = 90.0
    extra_body: dict[str, Any] = {}  # merged into each request (see BrainOption)
    # Models to switch between while it runs (the main one above is "main"), and
    # which one it starts with.
    options: dict[str, BrainOption] = {}
    use: str = "main"

    @model_validator(mode="after")
    def _known_use(self) -> BrainSettings:
        if self.use != "main" and self.use not in self.options:
            raise ValueError(f"brain.use: no brain option named {self.use!r}")
        if "main" in self.options:
            raise ValueError('brain.options: "main" is the main brain\'s name')
        return self

    def choices(self) -> dict[str, str]:
        """Option name -> model, the main brain first."""
        return {"main": self.model} | {k: v.model for k, v in self.options.items()}

    def pick(self, name: str) -> BrainSettings:
        """These settings with option `name` in place of the main model."""
        if name == "main":
            return self
        option = self.options[name]
        update: dict[str, Any] = {
            "model": option.model,
            "priority": option.priority,
            "extra_body": option.extra_body,
        }
        for key in ("temperature", "max_tokens", "disable_thinking"):
            if getattr(option, key) is not None:
                update[key] = getattr(option, key)
        return self.model_copy(update=update)


class SttSettings(_Strict):
    endpoint: str
    model: str
    language: str | None = "en"  # meetings are in English; None lets the model guess
    # Send the persona's and the participants' names as the request's prompt, so the
    # model spells them right. Only for models that take a prompt (Whisper).
    hints: bool = False


class TtsSettings(_Strict):
    kind: Literal["http", "tone"] = "http"  # "tone": beeps, for running without a voice model
    endpoint: str = ""
    model: str = ""
    voice: str = ""
    sample_rate: Annotated[int, Field(ge=8000, le=48000)] = 24000
    language: str | None = "English"  # sent as the speech request's `language`


class DeciderSettings(_Strict):
    """A decision model for the quick yes/no and pick-one calls (ADR-0007).

    kind "logprob": any OpenAI-compatible completions server; the prompt is laid out
    client side (`format`, see gate/logprob_decider.py) and the answer is read from the
    first token's log-probabilities. One token, so even a big shared model answers in a
    few hundred milliseconds. kind "systemone": a server speaking /v1/systemone.
    """

    endpoint: str
    kind: Literal["logprob", "systemone"] = "logprob"
    path: str = "/v1/systemone"  # systemone only
    model: str = ""  # logprob only
    format: str = "chatml-nothink"  # logprob only
    timeout_s: Annotated[float, Field(gt=0, le=30)] = 2.5
    priority: int | None = None  # only for a model shared with other work
    # Lines heard as another language or as nonsense below this are dropped.
    english_min: Annotated[float, Field(ge=0, le=1)] = 0.2
    # A line is a goodbye above this.
    goodbye_min: Annotated[float, Field(ge=0, le=1)] = 0.7


class LocalModelSettings(_Strict):
    """ONNX models run on the bot host's CPU, fetched once by `cumulus models fetch`."""

    directory: Path = Path("~/.local/share/cumulus/models").expanduser()
    threads: Annotated[int, Field(ge=1, le=16)] = 2
    vad: Literal["silero", "energy"] = "silero"  # "energy": no model needed (tests, demos)
    # "audience": Pipecat's addressee model (fetch first); off until measured on your meetings.
    addressee: Literal["audience", "off"] = "off"
    # "smart_turn": a mid-sentence pause doesn't end the turn (fetch first; ~110 ms per turn end).
    turn_detector: Literal["smart_turn", "off"] = "off"
    # How long an utterance the detector calls unfinished waits for the continuation.
    turn_hold_s: Annotated[float, Field(ge=0.2, le=5.0)] = 1.0


class ModelSettings(_Strict):
    brain: BrainSettings
    stt: SttSettings
    tts: TtsSettings
    decider: DeciderSettings | None = None
    # Asked when `decider` fails or times out (e.g. a small model on its own GPU behind
    # a big shared one). Its english_min/goodbye_min are ignored: `decider`'s apply.
    decider_fallback: DeciderSettings | None = None
    local: LocalModelSettings = LocalModelSettings()


class ControlSettings(_Strict):
    bind: str = "127.0.0.1"
    port: Annotated[int, Field(ge=1, le=65535)] = 8765
    token_secret: str = "CUMULUS_CONTROL_TOKEN"  # noqa: S105 - a secret's *name*
    # Host headers accepted by the MCP endpoint (DNS-rebinding protection).
    allowed_hosts: tuple[str, ...] = ("127.0.0.1:*", "localhost:*")
    max_sessions: Annotated[int, Field(ge=1, le=20)] = 3
    local_client_port: Annotated[int, Field(ge=1024, le=65535)] = 8770


class BrowserSettings(_Strict):
    executable: Path | None = None  # None: Playwright's default channel resolution
    headless: bool = True
    # Built by `make web-build`; defaults to the checkout's web/packages/inject/dist.
    inject_script: Path | None = None
    video_width: Annotated[int, Field(ge=160, le=1920)] = 640
    video_height: Annotated[int, Field(ge=120, le=1080)] = 480
    video_fps: Annotated[int, Field(ge=5, le=60)] = 24
    # Don't show other people's video in the bot's browser. On a host without a GPU,
    # drawing 5-6 videos takes most of the CPU (camera stutter, voice gaps); apps that
    # adapt streams to what is visible also stop sending them. Test it per platform.
    hide_incoming_video: bool = False


class InterruptionSettings(_Strict):
    """Talking over the persona pauses its voice; what was said decides the rest.

    Noise, a cough or an "mm-hm" resumes it from the same word; a stop phrase or
    a line for the persona yields the floor. Echo of its own voice never counts.
    """

    enabled: bool = True  # off: only a stop phrase or a line for it stops the voice
    # Talked over this long (speech, not noise) before it pauses; the panel changes it live.
    pause_after_s: Annotated[float, Field(ge=0.2, le=5.0)] = 1.2
    resume_after_s: Annotated[float, Field(ge=0.3, le=5.0)] = 1.0  # silence, then carry on
    max_pause_s: Annotated[float, Field(ge=1.0, le=30.0)] = 8.0  # held longer: give up the line
    min_words: Annotated[int, Field(ge=1, le=10)] = 3  # fewer, not for it: just a reaction
    # Someone talks over it about something else (not to it). "yield": stop, as a
    # person would; "resume": carry on (for chatty rooms).
    side_talk: Literal["yield", "resume"] = "yield"
    backchannels: tuple[str, ...] = (
        "yeah", "yes", "yep", "ok", "okay", "right", "sure", "mm", "mhm", "mm-hm",
        "uh-huh", "uh", "um", "hmm", "ah", "oh", "cool", "nice", "great", "true",
        "exactly", "got it", "i see", "haha", "wow", "alright",
    )  # fmt: skip
    stop_phrases: tuple[str, ...] = (
        "stop", "wait", "hold on", "shut up", "enough", "be quiet", "quiet",
        "hang on", "one sec", "one second", "never mind", "nevermind",
    )  # fmt: skip


class HomeSettings(_Strict):
    """A room the persona lives in, all day (a team room, a table to hang out at):
    it sits there as a resident, goes off to scheduled meetings, and comes back.
    If it can't get in, it keeps trying, more slowly each time."""

    platform: str
    url: Annotated[str, Field(max_length=2000)]
    name: Annotated[str, Field(max_length=80)] = "Home"
    # Someone in the room told it to leave: stay away this long before coming back.
    away_when_asked_s: Annotated[float, Field(ge=0, le=86_400)] = 1800.0


class PresencePolicy(_Strict):
    join_grace_s: Annotated[float, Field(ge=0)] = 600.0
    empty_grace_s: Annotated[float, Field(ge=0)] = 120.0
    max_duration_s: Annotated[float, Field(gt=0)] | None = 3600.0
    # Someone in the call muted it: switch the mic back on only when someone talks to
    # it by name (then answer). Off: it stays muted until the operator unmutes it.
    unmute_when_called: bool = True


class PlatformSettings(_Strict):
    # The logged-in browser may only ever be sent to these hosts ("*.example.com"
    # matches subdomains). An empty list disables the platform.
    allowed_hosts: tuple[str, ...] = ()
    username_secret: str | None = None
    password_secret: str | None = None
    greet_on_join: bool = False  # speak on arrival (off: talking while walking in is jarring)
    # Platform-specific DOM selectors overriding the driver's defaults.
    selectors: dict[str, str] = {}


Weekday = Literal["mon", "tue", "wed", "thu", "fri", "sat", "sun"]


class ScheduleEntry(_Strict):
    name: str
    days: tuple[Weekday, ...]
    time: str  # "HH:MM", local to tz
    tz: str = "UTC"
    platform: str
    target: str
    mode: Literal["meeting", "resident"] = "meeting"

    @field_validator("time")
    @classmethod
    def _hhmm(cls, v: str) -> str:
        hh, sep, mm = v.partition(":")
        if not (sep and hh.isdigit() and mm.isdigit() and 0 <= int(hh) < 24 and 0 <= int(mm) < 60):
            raise ValueError("time must be HH:MM (24h)")
        return f"{int(hh):02d}:{int(mm):02d}"


class RoomEntry(_Strict):
    """A meeting room the control panel offers to join (rooms are many; pick from these)."""

    name: Annotated[str, Field(min_length=1, max_length=80)]
    platform: str
    url: Annotated[str, Field(max_length=2000)]


class DiagnosticsSettings(_Strict):
    # Gate decisions for calibration: "evidence" = scores only, "full" adds the
    # judged transcript window (meeting content: kept retention_days only).
    decision_log: Literal["off", "evidence", "full"] = "off"
    retention_days: Annotated[int, Field(ge=1, le=90)] = 14


class VoiceSettings(_Strict):
    """Voiceprints: recognise voices heard in earlier meetings (hearing/voices.py).

    Biometric data: off unless enabled, kept in state_dir/voices.json (owner-only),
    listed and forgotten through the control API (/v1/voices). Needs the model
    from `cumulus models fetch` (speaker_campplus).
    """

    enabled: bool = False
    same_min: Annotated[float, Field(ge=0.3, le=0.95)] = 0.55  # cosine: "sounds like"
    margin: Annotated[float, Field(ge=0.0, le=0.5)] = 0.05  # over the runner-up voice
    threads: Annotated[int, Field(ge=1, le=8)] = 1


class AgentLinkSettings(_Strict):
    """The main agent this service works for (docs/integration/main-agent.md)."""

    base_url: HttpUrl
    token_secret: str = "CUMULUS_AGENT_TOKEN"  # noqa: S105 - a secret's *name*
    callback_token_secret: str = "CUMULUS_AGENT_CALLBACK_TOKEN"  # noqa: S105
    callback_base_url: HttpUrl  # how the main agent reaches this service


class Settings(_Strict):
    state_dir: Path = Path("~/.local/state/cumulus").expanduser()
    secrets_file: Path = DEFAULT_CONFIG_DIR / "secrets.env"
    persona_file: Path = DEFAULT_CONFIG_DIR / "persona.yaml"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    endpoints: dict[str, EndpointSettings]
    models: ModelSettings
    control: ControlSettings = ControlSettings()
    browser: BrowserSettings = BrowserSettings()
    presence: PresencePolicy = PresencePolicy()
    interruptions: InterruptionSettings = InterruptionSettings()
    platforms: dict[str, PlatformSettings] = {}
    schedules: tuple[ScheduleEntry, ...] = ()
    home: HomeSettings | None = None
    rooms: tuple[RoomEntry, ...] = ()
    agent: AgentLinkSettings | None = None
    diagnostics: DiagnosticsSettings = DiagnosticsSettings()
    voices: VoiceSettings = VoiceSettings()

    @model_validator(mode="before")
    @classmethod
    def _legacy_agent_key(cls, data: object) -> object:
        """Configs written before the rename say `skylink:`, with its secret names."""
        if isinstance(data, dict) and "skylink" in data:
            if "agent" in data:
                raise ValueError("use `agent:` only (skylink is its old name)")
            data = dict(data)
            legacy = data.pop("skylink")
            if isinstance(legacy, dict):
                legacy = {
                    "token_secret": "CUMULUS_SKYLINK_TOKEN",
                    "callback_token_secret": "CUMULUS_SKYLINK_CALLBACK_TOKEN",
                    **legacy,
                }
            data["agent"] = legacy
        return data

    @field_validator("state_dir", "secrets_file", "persona_file", mode="before")
    @classmethod
    def _expand(cls, v: object) -> object:
        return Path(v).expanduser() if isinstance(v, str) else v

    @field_validator("platforms", mode="before")
    @classmethod
    def _no_platforms(cls, v: object) -> object:
        return {} if v is None else v  # a YAML key with only comments parses as null

    @field_validator("schedules", "rooms", mode="before")
    @classmethod
    def _no_schedules(cls, v: object) -> object:
        return () if v is None else v

    def endpoint(self, name: str) -> EndpointSettings:
        try:
            return self.endpoints[name]
        except KeyError:
            raise KeyError(f"endpoint {name!r} is not defined under 'endpoints'") from None


class PersonaPhrases(_Strict):
    """Fixed lines, said without the model when someone clearly addressed the
    persona and the model produced no words. Never silence (in the persona's language)."""

    handed_off: str = "On it, I'm checking that now."
    failed: str = "Sorry, I lost that for a second. Could you say it again?"
    leaving: str = "Okay, bye!"
    # Said when it leaves for its next meeting while people are still talking.
    moving_on: str = "I have to hop over to my next meeting. Bye, everyone!"
    # Said (in turn) when someone is waiting for an answer and the model is slow
    # to start: a person would make a sound too. Empty: stay quiet while thinking.
    thinking: tuple[str, ...] = ("Hmm, let me think.", "One sec.", "Let me see.")


class Persona(_Strict):
    """Who the bot is. Configuration, never code (CONVENTIONS §7)."""

    name: str
    wake_words: tuple[str, ...] = ()
    eagerness: Annotated[float, Field(ge=0, le=10)] = 2.0
    personality: str
    context: str = ""  # company/team background; may be refreshed from AgentLink
    voice_style: str = ""  # default TTS style instruction
    phrases: PersonaPhrases = PersonaPhrases()
    # Avatar colors (catalog.json "palettes"): one name, or a weight map drawn
    # once per meeting, in percent. Palettes left out of the map share whatever
    # is left of 100, e.g. {violet: 50, sky: 25} gives the other five 5% each.
    palette: str | dict[str, float] = Field(default_factory=lambda: load_catalog().default_palette)

    @field_validator("palette")
    @classmethod
    def _known_palette(cls, v: str | dict[str, float]) -> str | dict[str, float]:
        catalog = load_catalog()
        if isinstance(v, str):
            if not v:
                return catalog.default_palette
            v = {v: 100.0}
        unknown = sorted(set(v) - set(catalog.palettes))
        if unknown:
            raise ValueError(
                f"unknown palette {unknown[0]!r}; choose from {', '.join(catalog.palettes)}"
            )
        if any(w < 0 for w in v.values()):
            raise ValueError("palette weights must not be negative")
        total = sum(v.values())
        if total > 100:
            raise ValueError(f"palette weights add up to {total:g}%, more than 100%")
        if total == 0 and len(v) == len(catalog.palettes):
            raise ValueError("palette weights are all zero")
        return next(iter(v)) if len(v) == 1 and total == 100 else v

    def palette_weights(self) -> dict[str, float]:
        """Every palette's chance in percent (sums to 100)."""
        if isinstance(self.palette, str):
            return {self.palette: 100.0}
        names = load_catalog().palettes
        rest = [n for n in names if n not in self.palette]
        share = (100.0 - sum(self.palette.values())) / len(rest) if rest else 0.0
        weights = {n: self.palette.get(n, share) for n in names}
        if not rest:  # a full map that adds up to less than 100: scale it up
            total = sum(weights.values())
            weights = {n: w * 100.0 / total for n, w in weights.items()}
        return {n: w for n, w in weights.items() if w > 0}

    def choose_palette(self, rng: random.Random) -> str:
        """Draw this meeting's palette."""
        weights = self.palette_weights()
        return rng.choices(list(weights), weights=list(weights.values()))[0]

    def all_names(self) -> tuple[str, ...]:
        return (self.name.lower(), *(w.lower() for w in self.wake_words))


def load_settings(path: Path) -> Settings:
    return Settings.model_validate(_read_yaml(path))


def load_persona(path: Path) -> Persona:
    return Persona.model_validate(_read_yaml(path))


def _read_yaml(path: Path) -> object:
    with path.open(encoding="utf-8") as fh:
        return yaml.safe_load(fh)
