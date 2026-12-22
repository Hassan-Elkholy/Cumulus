"""Composition root: the only place that constructs and wires components.

Everything else receives its dependencies. Reading this file top to bottom
shows the whole running system.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import random
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import httpx
import uvicorn
from fastapi import FastAPI
from pydantic import SecretStr

from cumulus.adapters.base import MeetingAdapter
from cumulus.adapters.browser.adapter import BrowserAdapter, BrowserOptions, PlatformDriver
from cumulus.adapters.browser.navigator import Navigator, SkillStore
from cumulus.adapters.local.adapter import LocalAdapter
from cumulus.adapters.mock.driver import MockMeetingDriver
from cumulus.adapters.tandem.driver import TandemDriver
from cumulus.agentlink.link import AgentLink, HttpAgentLink, NullAgentLink
from cumulus.audio.vad import EnergyVad, SileroVad, Vad
from cumulus.brain.llm import ChatClient
from cumulus.config.secrets import Secrets
from cumulus.config.settings import (
    DeciderSettings,
    Persona,
    PlatformSettings,
    ScheduleEntry,
    Settings,
)
from cumulus.control.api import create_app
from cumulus.control.scheduler import Scheduler
from cumulus.core.clock import SystemClock
from cumulus.core.log import event
from cumulus.gate.addressee import AudienceScorer
from cumulus.gate.decider import Decider, FallbackDecider, SystemOneDecider
from cumulus.gate.logprob_decider import FORMATS, LogprobDecider
from cumulus.gate.policy import Gate
from cumulus.hearing.stt import HttpTranscriber
from cumulus.hearing.turns import SmartTurn, TurnAssembler
from cumulus.hearing.voices import OnnxEmbedder, VoiceBook
from cumulus.models import model_path, read_lock
from cumulus.protocol.catalog import load_catalog
from cumulus.session.archive import ArchiveStore
from cumulus.session.decisionlog import DecisionLog
from cumulus.session.manager import ManagerConfig, ManagerError, SessionManager
from cumulus.session.session import SessionServices
from cumulus.voice.tts import HttpSynthesizer, Synthesizer, ToneSynthesizer

log = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INJECT = REPO_ROOT / "web/packages/inject/dist/inject.js"
LOCAL_CLIENT = REPO_ROOT / "web/apps/local-client/dist"
PANEL = REPO_ROOT / "web/apps/panel/dist"
LOCAL_URL = "http://127.0.0.1/local"  # placeholder target for the local adapter
MODELS_LOCK = REPO_ROOT / "models.lock.toml"

DRIVERS: dict[str, Callable[[Settings, Secrets], PlatformDriver]] = {
    "mock": lambda _s, _k: MockMeetingDriver(),
    "tandem": lambda s, k: TandemDriver.from_settings(s.platforms.get("tandem"), k),
}


class ConfigError(RuntimeError):
    """The configuration cannot produce a working service. Message is user-facing."""


@dataclass
class Runtime:
    settings: Settings
    http: httpx.AsyncClient
    manager: SessionManager
    scheduler: Scheduler
    api: FastAPI


def _endpoint(
    settings: Settings, secrets: Secrets, name: str
) -> tuple[str, SecretStr | None, float]:
    ep = settings.endpoint(name)
    key = secrets.get(ep.api_key_secret) if ep.api_key_secret else None
    if ep.api_key_secret and key is None:
        raise ConfigError(f"secret {ep.api_key_secret!r} for endpoint {name!r} is not set")
    return str(ep.base_url), key, ep.timeout_s


def build_vad_factory(settings: Settings) -> Callable[[], Vad]:
    local = settings.models.local
    if local.vad == "energy":
        return EnergyVad
    path = model_path(local.directory, read_lock(MODELS_LOCK), "silero_vad")
    if path is None:
        raise ConfigError("Silero VAD model missing: run `cumulus models fetch`")
    return lambda: SileroVad(path, threads=1)


def build_synthesizer(settings: Settings, secrets: Secrets, http: httpx.AsyncClient) -> Synthesizer:
    tts = settings.models.tts
    if tts.kind == "tone":
        return ToneSynthesizer(tts.sample_rate)
    base, key, timeout = _endpoint(settings, secrets, tts.endpoint)
    return HttpSynthesizer(
        http, base, tts.model, tts.voice, key, tts.sample_rate, timeout, tts.language
    )


def _decider(
    settings: Settings, secrets: Secrets, http: httpx.AsyncClient, dec: DeciderSettings
) -> Decider:
    base, key, _ = _endpoint(settings, secrets, dec.endpoint)
    if dec.kind == "systemone":
        root = base.rstrip("/").removesuffix("/v1")
        return SystemOneDecider(http, root + dec.path, key, dec.timeout_s)
    if not dec.model:
        raise ConfigError("a logprob decider needs `model`")
    if dec.format not in FORMATS:
        raise ConfigError(f"decider format must be one of {sorted(FORMATS)}")
    return LogprobDecider(http, base, dec.model, key, dec.format, dec.timeout_s, dec.priority)


def build_runtime(settings: Settings, persona: Persona, secrets: Secrets) -> Runtime:
    clock = SystemClock()
    catalog = load_catalog()
    http = httpx.AsyncClient(limits=httpx.Limits(max_connections=32, keepalive_expiry=120))

    m = settings.models
    stt_base, stt_key, stt_timeout = _endpoint(settings, secrets, m.stt.endpoint)
    transcriber = HttpTranscriber(
        http, stt_base, m.stt.model, stt_key, m.stt.language, stt_timeout, m.stt.hints
    )
    brain_base, brain_key, brain_timeout = _endpoint(settings, secrets, m.brain.endpoint)
    chat = ChatClient(http, brain_base, brain_key, brain_timeout)
    decider: Decider | None = None
    if m.decider is not None:
        decider = _decider(settings, secrets, http, m.decider)
        if m.decider_fallback is not None:
            decider = FallbackDecider(
                decider, _decider(settings, secrets, http, m.decider_fallback)
            )
    addressee = None
    if m.local.addressee == "audience":
        model_dir = model_path(m.local.directory, read_lock(MODELS_LOCK), "audience_encoder")
        if model_dir is None:
            raise ConfigError("Audience model missing: run `cumulus models fetch`")
        addressee = AudienceScorer(model_dir.parent, threads=m.local.threads)
    gate = Gate(
        persona.all_names(),
        decider,
        addressee=addressee,
        english_min=m.decider.english_min if m.decider else 0.2,
        goodbye_min=m.decider.goodbye_min if m.decider else 0.7,
    )
    turn_detector = None
    if m.local.turn_detector == "smart_turn":
        st_path = model_path(m.local.directory, read_lock(MODELS_LOCK), "smart_turn")
        if st_path is None:
            raise ConfigError("smart-turn model missing: run `cumulus models fetch`")
        turn_detector = SmartTurn(st_path, threads=m.local.threads)
    synthesizer = build_synthesizer(settings, secrets, http)
    vad_factory = build_vad_factory(settings)

    callback_token: SecretStr | None = None
    agent: AgentLink = NullAgentLink()
    if settings.agent is not None:
        token = secrets.get(settings.agent.token_secret)
        callback_token = secrets.get(settings.agent.callback_token_secret)
        if token is None or callback_token is None:
            raise ConfigError("agent is configured but its tokens are not set")
        agent = HttpAgentLink(
            http,
            str(settings.agent.base_url),
            token,
            str(settings.agent.callback_base_url).rstrip("/") + "/v1/delegations",
        )

    decision_log = None
    if settings.diagnostics.decision_log != "off":
        decision_log = DecisionLog(
            settings.state_dir / "decisions",
            settings.diagnostics.decision_log,
            settings.diagnostics.retention_days,
        )

    voices = None
    if settings.voices.enabled:
        vp_path = model_path(m.local.directory, read_lock(MODELS_LOCK), "speaker_campplus")
        if vp_path is None:
            raise ConfigError("voiceprint model missing: run `cumulus models fetch`")
        embedder = OnnxEmbedder(vp_path, threads=settings.voices.threads)
        voices = VoiceBook(
            settings.state_dir / "voices.json",
            embedder,
            embedder.model_id,
            same_min=settings.voices.same_min,
            margin=settings.voices.margin,
        )

    def services() -> SessionServices:
        return SessionServices(
            clock=clock,
            persona=persona,
            catalog=catalog,
            transcriber=transcriber,
            synthesizer=synthesizer,
            chat=chat,
            gate=gate,
            vad_factory=vad_factory,
            agent=agent,
            decision_log=decision_log,
            voices=voices,
            turns=(
                TurnAssembler(turn_detector, hold_s=m.local.turn_hold_s)
                if turn_detector is not None
                else None
            ),
        )

    inject = settings.browser.inject_script or DEFAULT_INJECT
    if not inject.exists():
        raise ConfigError(f"injected bridge not built: {inject} (run `make web-build`)")

    palette_rng = random.Random()  # noqa: S311 - a color pick, not security

    def pick_palette(platform: str) -> str:
        palette = persona.choose_palette(palette_rng)
        event(log, "avatar palette", platform=platform, palette=palette)
        return palette

    # Joins meetings described in words; the ways in it learns are kept as skills.
    navigator = Navigator(
        chat,
        m.brain.model,
        SkillStore(settings.state_dir / "skills"),
        extra=dict(m.brain.extra_body),
    )

    def adapter_factory(platform: str) -> MeetingAdapter:
        if platform == "local":
            return LocalAdapter(
                LOCAL_CLIENT, settings.control.local_client_port, palette=pick_palette(platform)
            )
        make_driver = DRIVERS.get(platform)
        if make_driver is None:
            raise ManagerError(f"no adapter for platform {platform!r}")
        return BrowserAdapter(
            make_driver(settings, secrets),
            BrowserOptions(
                inject_script=inject,
                profile_dir=settings.state_dir / "profiles" / platform,
                executable=settings.browser.executable,
                headless=settings.browser.headless,
                video=(
                    settings.browser.video_width,
                    settings.browser.video_height,
                    settings.browser.video_fps,
                ),
                palette=pick_palette(platform),
                hide_incoming_video=settings.browser.hide_incoming_video,
            ),
            navigator=navigator,
        )

    manager = SessionManager(
        ManagerConfig(
            # "local" (talk from your own browser) is always available on localhost.
            platforms={
                "local": PlatformSettings(allowed_hosts=("127.0.0.1",)),
                **settings.platforms,
            },
            presence=settings.presence,
            brain=m.brain,
            max_sessions=settings.control.max_sessions,
            display_name=persona.name,
            default_eagerness=persona.eagerness,
            interruptions=settings.interruptions,
            home=settings.home,
            archive=ArchiveStore(settings.state_dir / "meetings"),
        ),
        adapter_factory,
        services,
    )

    async def fire(entry: ScheduleEntry) -> None:
        await manager.start_scheduled(entry.platform, entry.target, entry.mode, entry.name)

    scheduler = Scheduler(clock, settings.schedules, settings.state_dir / "schedules.json", fire)
    control_token = secrets.get(settings.control.token_secret)
    if control_token is None:
        raise ConfigError(
            f"control token {settings.control.token_secret!r} is not set (run `cumulus init`)"
        )
    api = create_app(
        manager,
        scheduler,
        agent,
        control_token,
        callback_token,
        settings.control.allowed_hosts,
        settings.rooms,
        PANEL,
        voices,
    )
    return Runtime(settings, http, manager, scheduler, api)


async def serve(runtime: Runtime) -> None:
    cfg = runtime.settings.control
    server = uvicorn.Server(
        uvicorn.Config(
            runtime.api,
            host=cfg.bind,
            port=cfg.port,
            log_config=None,
            access_log=False,
            server_header=False,
        )
    )
    scheduler_task = asyncio.create_task(runtime.scheduler.run(), name="scheduler")
    home_task = asyncio.create_task(runtime.manager.keep_home(), name="home")
    archive_task = asyncio.create_task(runtime.manager.keep_archive(), name="archive")
    next_task = asyncio.create_task(runtime.manager.keep_next(), name="next-meeting")
    event(log, "control plane listening", bind=cfg.bind, port=cfg.port)
    try:
        await server.serve()
    finally:
        scheduler_task.cancel()
        home_task.cancel()
        archive_task.cancel()
        next_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await scheduler_task
        with contextlib.suppress(asyncio.CancelledError):
            await home_task
        await runtime.manager.shutdown()
        await runtime.http.aclose()
