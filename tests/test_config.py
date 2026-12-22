from __future__ import annotations

import random
from pathlib import Path

import pytest
from pydantic import ValidationError

from cumulus.config.secrets import SecretFileError, load_secrets
from cumulus.config.settings import Persona, ScheduleEntry, load_persona, load_settings

MINIMAL = """
endpoints:
  gpu: {base_url: "https://gpu.example/v1", api_key_secret: GPU_KEY}
models:
  brain: {endpoint: gpu, model: qwen}
  stt: {endpoint: gpu, model: parakeet-ultra}
  tts: {endpoint: gpu, model: voxcpm2, voice: sky}
"""


def test_secret_file_must_be_private(tmp_path: Path) -> None:
    f = tmp_path / "secrets.env"
    f.write_text("GPU_KEY=abc\n")
    f.chmod(0o644)
    with pytest.raises(SecretFileError, match="chmod 600"):
        load_secrets(f, environ={})


def test_secrets_env_overrides_file_and_values_stay_hidden(tmp_path: Path) -> None:
    f = tmp_path / "secrets.env"
    f.write_text("# comment\nGPU_KEY='from-file'\nOTHER=x\n")
    f.chmod(0o600)
    secrets = load_secrets(f, environ={"GPU_KEY": "from-env"})
    key = secrets.require("GPU_KEY")
    assert key.get_secret_value() == "from-env"
    assert "from-env" not in repr(secrets)
    assert "from-env" not in str(key)
    assert secrets.get("MISSING") is None
    with pytest.raises(KeyError):
        secrets.require("MISSING")


def test_malformed_secret_line_does_not_echo_content(tmp_path: Path) -> None:
    f = tmp_path / "secrets.env"
    f.write_text("supersecretvalue\n")
    f.chmod(0o600)
    with pytest.raises(SecretFileError) as err:
        load_secrets(f, environ={})
    assert "supersecretvalue" not in str(err.value)


def test_settings_minimal_and_strict(tmp_path: Path) -> None:
    p = tmp_path / "config.yaml"
    p.write_text(MINIMAL)
    s = load_settings(p)
    assert s.control.bind == "127.0.0.1", "localhost by default"
    assert s.models.brain.disable_thinking
    assert s.endpoint("gpu").api_key_secret == "GPU_KEY"
    p.write_text(MINIMAL + "\nsurprise: 1\n")
    with pytest.raises(ValidationError):
        load_settings(p)


def test_schedule_time_validation() -> None:
    entry = ScheduleEntry(name="scrum", days=("mon",), time="9:5", platform="tandem", target="x")
    assert entry.time == "09:05"
    with pytest.raises(ValidationError):
        ScheduleEntry(name="bad", days=("mon",), time="25:00", platform="tandem", target="x")


def test_persona_names(tmp_path: Path) -> None:
    p = tmp_path / "persona.yaml"
    p.write_text("name: Nova\nwake_words: [Novah]\npersonality: shy\n")
    persona = load_persona(p)
    assert persona.all_names() == ("nova", "novah")
    assert 0 <= persona.eagerness <= 10


@pytest.mark.parametrize("name", ["example.config.yaml", "example.persona.yaml"])
def test_shipped_examples_validate(name: str) -> None:
    path = Path(__file__).resolve().parents[1] / "config" / name
    if name.startswith("example.config"):
        load_settings(path)
    else:
        load_persona(path)


def test_commented_out_sections_mean_empty(tmp_path: Path) -> None:
    p = tmp_path / "config.yaml"
    p.write_text(MINIMAL + "\nplatforms:\n  # nothing yet\nschedules:\n  # none\n")
    s = load_settings(p)
    assert s.platforms == {}
    assert s.schedules == ()


def test_persona_palette_defaults_and_is_validated(tmp_path: Path) -> None:
    from cumulus.protocol.catalog import load_catalog

    catalog = load_catalog()
    p = tmp_path / "persona.yaml"
    p.write_text("name: Bot\npersonality: x\n")
    assert load_persona(p).palette == catalog.default_palette
    p.write_text("name: Bot\npersonality: x\npalette: pearl\n")
    assert load_persona(p).palette == "pearl"
    p.write_text("name: Bot\npersonality: x\npalette: constructor\n")
    with pytest.raises(ValidationError, match="unknown palette"):
        load_persona(p)


def _persona_with(tmp_path: Path, palette_yaml: str) -> Persona:
    p = tmp_path / "persona.yaml"
    p.write_text(f"name: Bot\npersonality: x\npalette: {palette_yaml}\n")
    return load_persona(p)


def test_palette_weights_share_the_rest_and_draws_follow_them(tmp_path: Path) -> None:
    persona = _persona_with(tmp_path, "{violet: 50, sky: 25}")
    weights = persona.palette_weights()
    assert weights["violet"] == 50
    assert weights["sky"] == 25
    others = [w for n, w in weights.items() if n not in ("violet", "sky")]
    assert len(others) == 5
    assert all(w == pytest.approx(5) for w in others)
    assert sum(weights.values()) == pytest.approx(100)

    rng = random.Random(1234)
    draws = [persona.choose_palette(rng) for _ in range(20_000)]
    assert draws.count("violet") / len(draws) == pytest.approx(0.5, abs=0.02)
    assert draws.count("sky") / len(draws) == pytest.approx(0.25, abs=0.02)
    assert draws.count("pearl") / len(draws) == pytest.approx(0.05, abs=0.01)


def test_single_palette_always_wins(tmp_path: Path) -> None:
    persona = _persona_with(tmp_path, "mint")
    rng = random.Random(1)
    assert {persona.choose_palette(rng) for _ in range(50)} == {"mint"}


@pytest.mark.parametrize(
    ("palette_yaml", "message"),
    [
        ("{violet: 80, sky: 30}", "more than 100"),
        ("{violet: -5}", "negative"),
        ("{violet: 50, plaid: 10}", "unknown palette"),
    ],
)
def test_bad_palette_weights_are_rejected(tmp_path: Path, palette_yaml: str, message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        _persona_with(tmp_path, palette_yaml)


def test_legacy_skylink_key_still_works_with_its_old_secret_names(tmp_path: Path) -> None:
    from cumulus.config.settings import Settings

    base = {
        "endpoints": {"gpu": {"base_url": "https://x/v1"}},
        "models": {
            "brain": {"endpoint": "gpu", "model": "m"},
            "stt": {"endpoint": "gpu", "model": "s"},
            "tts": {"kind": "tone"},
        },
    }
    link = {"base_url": "http://127.0.0.1:5001", "callback_base_url": "http://127.0.0.1:8765"}
    old = Settings.model_validate({**base, "skylink": link})
    assert old.agent is not None
    assert old.agent.token_secret == "CUMULUS_SKYLINK_TOKEN"
    new = Settings.model_validate({**base, "agent": link})
    assert new.agent is not None
    assert new.agent.token_secret == "CUMULUS_AGENT_TOKEN"
