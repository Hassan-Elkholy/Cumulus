"""Fetch pinned model files once, verifying their hashes (CONVENTIONS §2.3).

The service never downloads anything at runtime. This runs only when an
operator asks for it (`cumulus models fetch`).
"""

from __future__ import annotations

import hashlib
import tomllib
import urllib.request
from dataclasses import dataclass
from pathlib import Path

MAX_MODEL_BYTES = 2 * 1024**3


class ModelFetchError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class ModelPin:
    name: str
    file: str
    url: str
    sha256: str
    subdir: str = ""  # models made of several files live in their own folder

    def path(self, directory: Path) -> Path:
        return directory / self.subdir / self.file if self.subdir else directory / self.file


def read_lock(path: Path) -> list[ModelPin]:
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    pins = []
    for name, spec in data.get("models", {}).items():
        if not str(spec["url"]).startswith("https://"):
            raise ModelFetchError(f"{name}: only https URLs are allowed")
        subdir = str(spec.get("subdir", ""))
        for part in (spec["file"], subdir):
            if "/" in part or "\\" in part or part.startswith("."):
                raise ModelFetchError(f"{name}: file and subdir must be plain names")
        pins.append(ModelPin(name, spec["file"], spec["url"], spec["sha256"].lower(), subdir))
    return pins


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(pins: list[ModelPin], directory: Path) -> list[str]:
    """Download missing or mismatched files. Returns a line of status per model."""
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    report = []
    for pin in pins:
        target = pin.path(directory)
        target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        if target.exists() and sha256_of(target) == pin.sha256:
            report.append(f"{pin.name}: ok (cached)")
            continue
        tmp = target.with_suffix(target.suffix + ".part")
        h = hashlib.sha256()
        size = 0
        with urllib.request.urlopen(pin.url, timeout=60) as resp, tmp.open("wb") as out:  # noqa: S310 - https enforced in read_lock
            for block in iter(lambda: resp.read(1 << 20), b""):
                size += len(block)
                if size > MAX_MODEL_BYTES:
                    tmp.unlink(missing_ok=True)
                    raise ModelFetchError(f"{pin.name}: larger than allowed")
                h.update(block)
                out.write(block)
        if h.hexdigest() != pin.sha256:
            tmp.unlink(missing_ok=True)
            raise ModelFetchError(f"{pin.name}: sha256 mismatch, refusing to install")
        tmp.replace(target)
        report.append(f"{pin.name}: fetched ({size} bytes)")
    return report


def model_path(directory: Path, pins: list[ModelPin], name: str) -> Path | None:
    """The verified local path of a model, or None if not fetched."""
    for pin in pins:
        if pin.name == name:
            path = pin.path(directory)
            return path if path.exists() else None
    return None
