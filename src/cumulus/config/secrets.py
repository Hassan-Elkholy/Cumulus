"""The only module that reads secrets.

Secrets come from the process environment or from a `KEY=VALUE` file that must
not be readable by group or others; the environment wins. Values are wrapped in
`SecretStr` so they do not leak through `repr`, logs or error messages.
"""

from __future__ import annotations

import os
import stat
from collections.abc import Mapping
from pathlib import Path

from pydantic import SecretStr


class SecretFileError(RuntimeError):
    """The secrets file exists but is unsafe or malformed."""


class Secrets:
    """Looks secrets up by name, in the environment first and then the file."""

    def __init__(self, file_values: Mapping[str, str], environ: Mapping[str, str]) -> None:
        self._file = dict(file_values)
        self._environ = environ

    def get(self, name: str) -> SecretStr | None:
        value = self._environ.get(name) or self._file.get(name)
        return SecretStr(value) if value else None

    def require(self, name: str) -> SecretStr:
        value = self.get(name)
        if value is None:
            raise KeyError(f"secret {name!r} is not configured (env or secrets file)")
        return value

    def __repr__(self) -> str:
        return f"Secrets(file_names={sorted(self._file)})"


def load_secrets(path: Path | None, environ: Mapping[str, str] | None = None) -> Secrets:
    file_values = _read_secret_file(path) if path is not None and path.exists() else {}
    return Secrets(file_values, os.environ if environ is None else environ)


def _read_secret_file(path: Path) -> dict[str, str]:
    mode = path.stat().st_mode
    if mode & (stat.S_IRWXG | stat.S_IRWXO):
        raise SecretFileError(
            f"{path} is accessible by group/others (mode {stat.S_IMODE(mode):o}); "
            f"run: chmod 600 {path}"
        )
    values: dict[str, str] = {}
    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        key, sep, value = line.partition("=")
        if not sep or not key.strip():
            # Never echo the line itself: it may contain a secret.
            raise SecretFileError(f"{path}:{lineno}: expected KEY=VALUE")
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values
