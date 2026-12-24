"""Server logs: readable text by default, one JSON object per line with ``SKYWATCH_LOG_FORMAT=json``.

    log = get_logger("live")
    log.info("incident opened", extra={"incident_id": inc.incident_id, "priority": inc.priority})

Everything in ``extra`` becomes a field of its own, so a collector can filter on ``incident_id`` without
parsing sentences. ``SKYWATCH_LOG_LEVEL`` is debug, info (default), warning or error.

Never put keys, tokens, webhook URLs or coordinates in a log line.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import os
import sys
from typing import Any

_STANDARD = set(vars(logging.LogRecord("", 0, "", 0, "", (), None))) | {"message", "asctime", "taskName", "color_message"}
LEVELS = ("debug", "info", "warning", "error")


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(f"skywatch.{name}")


def _fields(r: logging.LogRecord) -> dict[str, Any]:
    return {k: v for k, v in vars(r).items() if k not in _STANDARD}


def _one_line(s: str) -> str:
    """Node names and error texts come from outside: no line breaks or terminal escapes."""
    return "".join(c if c.isprintable() else repr(c)[1:-1] for c in s)


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        d: dict[str, Any] = {
            "ts": dt.datetime.fromtimestamp(record.created, dt.UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
            "level": record.levelname.lower(), "logger": record.name.removeprefix("skywatch."), "msg": record.getMessage()}
        d |= {k: v for k, v in _fields(record).items() if k not in d}
        if record.exc_info:
            d["exc"] = self.formatException(record.exc_info)
        return json.dumps(d, default=str)


class TextFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        when = dt.datetime.fromtimestamp(record.created).strftime("%H:%M:%S")
        level = "" if record.levelno == logging.INFO else f"{record.levelname} "
        extra = "".join(f" {k}={v}" for k, v in _fields(record).items())
        line = f"{when} {level}[{record.name.removeprefix('skywatch.')}] " + _one_line(record.getMessage() + extra)
        return line + ("\n" + self.formatException(record.exc_info) if record.exc_info else "")


def setup() -> None:
    """Configure logging for a server process (the CLI calls this; importing skywatch never does)."""
    h = logging.StreamHandler(sys.stdout)
    h.setFormatter(JsonFormatter() if os.environ.get("SKYWATCH_LOG_FORMAT", "").lower() == "json" else TextFormatter())
    root = logging.getLogger()
    root.handlers[:] = [h]
    root.setLevel(logging.WARNING)
    level = (os.environ.get("SKYWATCH_LOG_LEVEL") or "info").lower()
    logging.getLogger("skywatch").setLevel(level.upper() if level in LEVELS else "INFO")
