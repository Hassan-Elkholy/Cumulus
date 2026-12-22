"""Logging setup and helpers.

Events are logged as a short message plus key=value fields. Never pass audio,
transcripts or secrets to these helpers at INFO or above (CONVENTIONS §3).
"""

from __future__ import annotations

import logging
import sys
from typing import Any

_RESERVED = frozenset(vars(logging.makeLogRecord({})).keys()) | {
    "message",
    "asctime",
    "color_message",
}


class _KeyValueFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        base = super().format(record)
        fields = {k: v for k, v in vars(record).items() if k not in _RESERVED}
        if not fields:
            return base
        rendered = " ".join(f"{k}={_render(v)}" for k, v in sorted(fields.items()))
        return f"{base} | {rendered}"


def _render(value: Any) -> str:
    text = str(value)
    if len(text) > 200:
        text = text[:197] + "..."
    return text if " " not in text else repr(text)


def configure(level: str = "INFO") -> None:
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(_KeyValueFormatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level.upper())
    for noisy in ("httpx", "httpcore", "uvicorn.access"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def event(logger: logging.Logger, message: str, level: int = logging.INFO, **fields: Any) -> None:
    """Log a structured event: `event(log, "session joined", session=sid, platform=p)`."""
    if logger.isEnabledFor(level):
        logger.log(level, message, extra={k: v for k, v in fields.items() if k not in _RESERVED})
