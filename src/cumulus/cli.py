"""Command line: set up, check, run the service, or join one meeting in the foreground."""

from __future__ import annotations

import argparse
import asyncio
import os
import secrets as pysecrets
import signal
import sys
from pathlib import Path

from cumulus import __version__
from cumulus.config.secrets import SecretFileError, load_secrets
from cumulus.config.settings import DEFAULT_CONFIG_DIR, load_persona, load_settings
from cumulus.core import log as logsetup

EXAMPLES = Path(__file__).resolve().parents[2] / "config"
# Bind addresses that mean "every interface": not browsable, so the printed link names loopback.
WILDCARD_HOSTS = {"0.0.0.0": "127.0.0.1", "::": "[::1]"}  # noqa: S104 (compared, never bound)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="cumulus", description=__doc__)
    ap.add_argument("--version", action="version", version=__version__)
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG_DIR / "config.yaml")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("init", help="create config files and a control token")
    sub.add_parser("check", help="validate configuration and secrets")
    sub.add_parser("serve", help="run the control plane, scheduler and sessions")
    sub.add_parser("panel-url", help="print the control panel link (it contains the token)")
    models = sub.add_parser("models", help="manage local model files")
    models.add_argument("action", choices=["fetch"])
    talk = sub.add_parser("talk", help="talk to the persona from your own browser")
    talk.add_argument("--eagerness", type=float)
    join = sub.add_parser("join", help="join one meeting in the foreground (Ctrl-C leaves)")
    join.add_argument("--platform", required=True)
    join.add_argument("--url", required=True)
    join.add_argument("--resident", action="store_true")
    join.add_argument("--eagerness", type=float)
    args = ap.parse_args(argv)

    try:
        if args.cmd == "init":
            return _init(args.config)
        if args.cmd == "models":
            return _models(args.config)
        if args.cmd == "panel-url":
            return _panel_url(args.config)
        return asyncio.run(_run(args))
    except (SecretFileError, FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


def _init(config: Path) -> int:
    directory = config.parent
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    for name, example in (
        ("config.yaml", "example.config.yaml"),
        ("persona.yaml", "example.persona.yaml"),
    ):
        target = directory / name
        if not target.exists():
            target.write_text((EXAMPLES / example).read_text(encoding="utf-8"), encoding="utf-8")
            print(f"wrote {target}")
    secrets_file = directory / "secrets.env"
    existing = secrets_file.read_text(encoding="utf-8") if secrets_file.exists() else ""
    if "CUMULUS_CONTROL_TOKEN=" not in existing:
        fd = os.open(secrets_file, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        with os.fdopen(fd, "a", encoding="utf-8") as fh:
            fh.write(f"CUMULUS_CONTROL_TOKEN={pysecrets.token_urlsafe(32)}\n")
        print(f"added a control token to {secrets_file}")
    secrets_file.chmod(0o600)
    print(
        "next: edit config.yaml and persona.yaml, then `cumulus models fetch` and `cumulus check`"
    )
    return 0


def panel_url(bind: str, port: int, token: str) -> str:
    """The operator's link. The token rides in the fragment, so no server or proxy ever sees it."""
    host = WILDCARD_HOSTS.get(bind, bind)
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    return f"http://{host}:{port}/panel/#token={token}"


def _panel_url(config: Path) -> int:
    settings = load_settings(config)
    token = load_secrets(settings.secrets_file).get(settings.control.token_secret)
    if token is None:
        raise ValueError(
            f"control token {settings.control.token_secret!r} is not set (run `cumulus init`)"
        )
    if settings.control.bind in WILDCARD_HOSTS:
        print(
            "note: bound to all interfaces; swap the host below for this machine's address",
            file=sys.stderr,
        )
    print(panel_url(settings.control.bind, settings.control.port, token.get_secret_value()))
    return 0


def _models(config: Path) -> int:
    from cumulus.app import MODELS_LOCK
    from cumulus.models import fetch, read_lock

    settings = load_settings(config)
    for line in fetch(read_lock(MODELS_LOCK), settings.models.local.directory):
        print(line)
    return 0


async def _run(args: argparse.Namespace) -> int:
    from cumulus.app import build_runtime, serve

    settings = load_settings(args.config)
    persona = load_persona(settings.persona_file)
    secrets = load_secrets(settings.secrets_file)
    logsetup.configure(settings.log_level)
    runtime = build_runtime(settings, persona, secrets)
    if args.cmd == "check":
        print(f"ok: persona {persona.name!r}, platforms {runtime.manager.platforms()}")
        await runtime.http.aclose()
        return 0
    if args.cmd == "serve":
        await serve(runtime)
        return 0
    # join / talk: one session in the foreground
    if args.cmd == "talk":
        from cumulus.app import LOCAL_URL

        session = await runtime.manager.start(
            "local", LOCAL_URL, "resident", args.eagerness, title="local chat"
        )
    else:
        session = await runtime.manager.start(
            args.platform, args.url, "resident" if args.resident else "meeting", args.eagerness
        )
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, lambda: asyncio.ensure_future(session.leave("interrupted")))
    await runtime.manager.wait_idle()
    recent = runtime.manager.history()
    print(f"session ended: {recent[-1]['end_reason'] if recent else 'unknown'}")
    await runtime.http.aclose()
    return 0


if __name__ == "__main__":
    sys.exit(main())
