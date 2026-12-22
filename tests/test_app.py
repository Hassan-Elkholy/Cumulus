from __future__ import annotations

from pathlib import Path

import pytest

from cumulus.adapters.tandem.driver import TandemDriver
from cumulus.app import DEFAULT_INJECT, ConfigError, build_runtime
from cumulus.config.secrets import Secrets
from cumulus.config.settings import Persona, PlatformSettings, Settings
from cumulus.models import ModelFetchError, read_lock

PERSONA = Persona(name="Nova", personality="Shy.")


def settings(tmp_path: Path, **extra: object) -> Settings:
    data: dict[str, object] = {
        "state_dir": str(tmp_path / "state"),
        "endpoints": {"gpu": {"base_url": "https://gpu.example/v1", "api_key_secret": "GPU_KEY"}},
        "models": {
            "brain": {"endpoint": "gpu", "model": "m"},
            "stt": {"endpoint": "gpu", "model": "s"},
            "tts": {"kind": "tone"},
            "local": {"vad": "energy"},
        },
        "platforms": {"mock": {"allowed_hosts": ["127.0.0.1"]}},
        "browser": {
            "inject_script": str(
                DEFAULT_INJECT if DEFAULT_INJECT.exists() else tmp_path / "inject.js"
            )
        },
    }
    data.update(extra)
    if not DEFAULT_INJECT.exists():
        (tmp_path / "inject.js").write_text("// stub")
    return Settings.model_validate(data)


async def test_runtime_wires_up(tmp_path: Path) -> None:
    secrets = Secrets({"GPU_KEY": "k", "CUMULUS_CONTROL_TOKEN": "t"}, {})
    rt = build_runtime(settings(tmp_path), PERSONA, secrets)
    assert rt.manager.platforms() == ["local", "mock"]  # "local" is always available
    assert rt.scheduler.entries() == []
    await rt.http.aclose()


async def test_runtime_fails_closed_without_tokens(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="control token"):
        build_runtime(settings(tmp_path), PERSONA, Secrets({"GPU_KEY": "k"}, {}))
    with pytest.raises(ConfigError, match="GPU_KEY"):
        build_runtime(settings(tmp_path), PERSONA, Secrets({"CUMULUS_CONTROL_TOKEN": "t"}, {}))


async def test_silero_vad_requires_fetched_model(tmp_path: Path) -> None:
    s = settings(
        tmp_path,
        models={
            "brain": {"endpoint": "gpu", "model": "m"},
            "stt": {"endpoint": "gpu", "model": "s"},
            "tts": {"kind": "tone"},
            "local": {"vad": "silero", "directory": str(tmp_path / "models")},
        },
    )
    with pytest.raises(ConfigError, match="models fetch"):
        build_runtime(s, PERSONA, Secrets({"GPU_KEY": "k", "CUMULUS_CONTROL_TOKEN": "t"}, {}))


def test_lockfile_rules(tmp_path: Path) -> None:
    good = tmp_path / "ok.toml"
    good.write_text('[models.a]\nfile = "a.onnx"\nurl = "https://x/a.onnx"\nsha256 = "AB"\n')
    (pin,) = read_lock(good)
    assert pin.sha256 == "ab"
    for body in (
        '[models.a]\nfile = "a"\nurl = "http://x/a"\nsha256 = "ab"\n',
        '[models.a]\nfile = "../a"\nurl = "https://x/a"\nsha256 = "ab"\n',
    ):
        bad = tmp_path / "bad.toml"
        bad.write_text(body)
        with pytest.raises(ModelFetchError):
            read_lock(bad)


def test_repo_lockfile_is_valid() -> None:
    pins = read_lock(Path(__file__).resolve().parents[1] / "models.lock.toml")
    assert {p.name for p in pins} >= {"silero_vad"}
    assert all(len(p.sha256) == 64 for p in pins)


def test_tandem_selectors_overridable_but_typos_rejected() -> None:
    d = TandemDriver.from_settings(
        PlatformSettings(allowed_hosts=("tandem.chat",), selectors={"leave_call": "#bye"}),
        Secrets({}, {}),
    )
    assert d._sel.leave_call == "#bye"
    with pytest.raises(ValueError, match="unknown tandem selectors"):
        TandemDriver.from_settings(PlatformSettings(selectors={"leave_cal": "#x"}), Secrets({}, {}))
