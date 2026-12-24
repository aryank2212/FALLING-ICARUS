"""Settings: one TOML file for how a station is set up, environment variables for secrets.

Every setting has an environment variable, which is what the code reads. ``load`` fills those in, and the
first source that has a value wins:

1. command-line options
2. keys saved in the dashboard's settings (only when ``$SKYWATCH_ENV_FILE`` names a file of its own, as in Docker)
3. environment variables; one that is set but empty counts as not set
4. ``.env`` in the working directory
5. ``skywatch.toml`` or ``config/skywatch.toml`` in the working directory, or the file ``$SKYWATCH_CONFIG`` names

Secrets (API keys, tokens, webhook URLs) are refused in the TOML file. Any of them can also come from a file, for Docker and systemd secrets: ``GEMINI_API_KEY_FILE=/run/secrets/gemini``.

``skywatch config show`` prints every setting with its source, ``skywatch config check`` reports mistakes.
"""

from __future__ import annotations

import difflib
import math
import os
import tomllib
from collections.abc import MutableMapping
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

SEARCH = ("skywatch.toml", "config/skywatch.toml")


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class Key:
    env: str
    kind: type                          # float, int, bool, str, or list (of strings, comma-separated in the environment)
    lo: float = -math.inf
    hi: float = math.inf
    choices: tuple[str, ...] = ()


KEYS: dict[str, Key] = {
    "station.lat": Key("SKYWATCH_LAT", float, -90, 90),
    "station.lon": Key("SKYWATCH_LON", float, -180, 180),
    "station.radius_km": Key("SKYWATCH_RADIUS_KM", float, 1, 460),
    "server.host": Key("SKYWATCH_HOST", str),
    "server.port": Key("SKYWATCH_PORT", int, 1, 65535),
    "server.data_dir": Key("SKYWATCH_DATA_DIR", str),
    "server.allowed_hosts": Key("SKYWATCH_ALLOWED_HOSTS", list),
    "server.trusted_proxies": Key("FORWARDED_ALLOW_IPS", list),
    "adsb.provider": Key("ADSB_PROVIDER", str, choices=("adsb.lol", "airplanes.live", "opensky")),
    "adsb.fallback": Key("ADSB_FALLBACK", str, choices=("adsb.lol", "airplanes.live", "opensky", "none")),
    "adsb.database": Key("SKYWATCH_DB", str),
    "adsb.retention_days": Key("SKYWATCH_RETENTION_DAYS", float, 0),
    "live.settle_s": Key("SKYWATCH_SETTLE_S", float, 0),
    "live.memory_hours": Key("SKYWATCH_LIVE_HOURS", float, 0.1),
    "agent.brain": Key("SKYWATCH_BRAIN", str, choices=("scripted", "gemini", "claude", "ollama", "auto")),
    "agent.offline": Key("SKYWATCH_OFFLINE", bool),
    "agent.gemini_model": Key("GEMINI_MODEL", str),
    "agent.anthropic_model": Key("ANTHROPIC_MODEL", str),
    "agent.ollama_host": Key("OLLAMA_HOST", str),
    "agent.ollama_model": Key("OLLAMA_MODEL", str),
    "agent.ollama_vision_model": Key("OLLAMA_VISION_MODEL", str),
    "agent.ollama_num_ctx": Key("OLLAMA_NUM_CTX", int, 1024),
    "agent.overpass_url": Key("SKYWATCH_OVERPASS_URL", str),
    "agent.max_tool_calls": Key("SKYWATCH_MAX_TOOL_CALLS", int, 1),
    "agent.case_timeout_s": Key("SKYWATCH_CASE_TIMEOUT_S", float, 0),
    "agent.tool_timeout_s": Key("SKYWATCH_TOOL_TIMEOUT_S", float, 0),
    "agent.tool_workers": Key("SKYWATCH_TOOL_WORKERS", int, 1),
    "alerts.min_priority": Key("SKYWATCH_ALERT_MIN_PRIORITY", float, 0, 1),
    "alerts.max_per_hour": Key("SKYWATCH_ALERT_MAX_PER_HOUR", int, 0),
    "alerts.dashboard_url": Key("SKYWATCH_ALERT_DASHBOARD_URL", str),
    "alerts.include_location": Key("SKYWATCH_ALERT_INCLUDE_LOCATION", bool),
    "alerts.allow_private": Key("SKYWATCH_ALERT_ALLOW_PRIVATE", bool),
    "alerts.feed_down_minutes": Key("SKYWATCH_ALERT_FEED_DOWN_MIN", float, 0),
    "auto_investigate.enabled": Key("SKYWATCH_AUTO_INVESTIGATE", bool),
    "auto_investigate.min_priority": Key("SKYWATCH_AUTO_MIN_PRIORITY", float, 0, 1),
    "auto_investigate.per_hour": Key("SKYWATCH_AUTO_PER_HOUR", int, 0),
    "auto_investigate.per_day": Key("SKYWATCH_AUTO_PER_DAY", int, 0),
    "auto_investigate.max_queue": Key("SKYWATCH_AUTO_MAX_QUEUE", int, 0),
    "log.level": Key("SKYWATCH_LOG_LEVEL", str, choices=("debug", "info", "warning", "error")),
    "log.format": Key("SKYWATCH_LOG_FORMAT", str, choices=("text", "json")),
}
# settings the TOML file refuses, because their values are secret
ENV_ONLY = ("GEMINI_API_KEY", "ANTHROPIC_API_KEY", "OPENSKY_CLIENT_ID", "OPENSKY_CLIENT_SECRET", "WORLDNEWSAPI_KEY",
           "SKYWATCH_DASHBOARD_TOKEN", "SKYWATCH_METRICS_TOKEN", "SKYWATCH_NODE_KEYS", "SKYWATCH_ALERT_NTFY",
           "SKYWATCH_ALERT_NTFY_TOKEN", "SKYWATCH_ALERT_SLACK", "SKYWATCH_ALERT_DISCORD", "SKYWATCH_ALERT_WEBHOOK",
           "SKYWATCH_ALERT_WEBHOOK_SECRET")
_ENV_ONLY_WORDS = ("key", "token", "secret", "password", "ntfy", "slack", "discord", "webhook")


def to_env(name: str, k: Key, v: Any) -> str:
    """A TOML value as its environment variable, or ConfigError."""
    want = {float: "a number", int: "a whole number", bool: "true or false", str: "text in quotes",
            list: "a list of texts"}[k.kind]
    if k.kind is list:
        if not isinstance(v, list) or not all(isinstance(x, str) and "," not in x for x in v):
            raise ConfigError(f"{name} must be {want}")
        return ",".join(v)
    ok = isinstance(v, k.kind) if k.kind in (bool, str) else isinstance(v, int if k.kind is int else (int, float)) and not isinstance(v, bool)
    if not ok:
        raise ConfigError(f"{name} must be {want}, not {v!r}")
    s = ("1" if v else "0") if k.kind is bool else str(v)
    if why := problem(k, s):
        raise ConfigError(f"{name} {why}")
    return s


def problem(k: Key, s: str) -> str | None:
    """What is wrong with the text ``s`` as a value for ``k``, if anything."""
    if k.kind in (int, float):
        try:
            x = float(k.kind(s))
        except ValueError:
            return f"must be a {'whole ' if k.kind is int else ''}number, not {s!r}"
        if not k.lo <= x <= k.hi:
            return f"must be {f'at least {k.lo:g}' if k.hi == math.inf else f'between {k.lo:g} and {k.hi:g}'}, not {s}"
    elif k.kind is bool and s not in ("0", "1"):
        return f"must be 1 or 0, not {s!r}"
    elif k.choices and s.lower() not in k.choices:
        return f"must be one of {', '.join(k.choices)}, not {s!r}"
    return None


@dataclass
class Config:
    path: Path | None = None
    fusion: dict[str, Any] = field(default_factory=dict)     # [fusion]: starting values for matcher.FusionParams
    source: dict[str, str] = field(default_factory=dict)     # environment variable -> where its value came from


def _parse_env_file(path: Path) -> dict[str, str]:
    out = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def _fusion(d: dict[str, Any]) -> dict[str, Any]:
    if not d:
        return d
    from .fusion.matcher import FusionParams
    default = FusionParams()
    known = {f.name for f in fields(FusionParams)}
    for k, v in d.items():
        if k not in known:
            raise ConfigError(f"unknown setting fusion.{k}" + _hint(k, known))
        cur = getattr(default, k)
        if isinstance(cur, dict):
            if not isinstance(v, dict) or set(v) != set(cur) or not all(_number(x) for x in v.values()):
                raise ConfigError(f"fusion.{k} needs a number for each of {', '.join(cur)}")
        elif not (isinstance(v, bool) if isinstance(cur, bool) else _number(v)):
            raise ConfigError(f"fusion.{k} must be {'true or false' if isinstance(cur, bool) else 'a number'}, not {v!r}")
    return d


def _number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _hint(word: str, known: Any) -> str:
    m = difflib.get_close_matches(word, list(known), 1)
    return f"; did you mean {m[0]}?" if m else ""


def read_toml(path: Path) -> tuple[dict[str, str], dict[str, Any]]:
    """(environment variables, fusion parameters) from a config file. Unknown names are errors, not ignored."""
    try:
        doc = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError) as e:
        raise ConfigError(f"cannot read {path}: {e}") from e
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"{path}: {e}") from e
    out: dict[str, str] = {}
    fusion = doc.pop("fusion", {})
    if not isinstance(fusion, dict):
        raise ConfigError(f"{path}: fusion must be a section")
    try:
        for section, body in doc.items():
            if not isinstance(body, dict):
                raise ConfigError(f"'{section}' is outside any section" + _hint(f".{section}", KEYS))
            for k, v in body.items():
                name = f"{section}.{k}"
                if name not in KEYS:
                    if any(w in k.lower() for w in _ENV_ONLY_WORDS):
                        raise ConfigError(f"{name}: keys, tokens and webhook URLs do not belong in this file; set them in the environment or .env")
                    raise ConfigError(f"unknown setting {name}" + _hint(name, KEYS))
                out[KEYS[name].env] = to_env(name, KEYS[name], v)
        return out, _fusion(fusion)
    except ConfigError as e:
        raise ConfigError(f"{path}: {e}") from None


def load(env: MutableMapping[str, str] | None = None, cwd: Path = Path()) -> Config:
    """Fill ``env`` (``os.environ``) from every source below the ones that already set a value."""
    e = os.environ if env is None else env
    cfg = Config(source={k: "environment" for k in (*(k.env for k in KEYS.values()), *ENV_ONLY) if e.get(k)})

    def fill(values: dict[str, str], source: str) -> None:
        for k, v in values.items():
            if v and not e.get(k):
                e[k] = v
                cfg.source[k] = source

    saved, dotenv = e.get("SKYWATCH_ENV_FILE"), cwd / ".env"
    try:
        if saved and Path(saved).is_file() and not (dotenv.exists() and dotenv.samefile(saved)):
            for k, v in _parse_env_file(Path(saved)).items():   # newer than the environment the container was made with
                if v:
                    e[k], cfg.source[k] = v, "dashboard settings"
        if dotenv.is_file():
            fill(_parse_env_file(dotenv), ".env")
        for k in ENV_ONLY:
            f = e.get(f"{k}_FILE")
            if f and not e.get(k):
                fill({k: Path(f).read_text().strip()}, f)
    except (OSError, UnicodeDecodeError) as x:
        raise ConfigError(str(x)) from x
    named = e.get("SKYWATCH_CONFIG")
    if named and not Path(named).is_file():
        raise ConfigError(f"$SKYWATCH_CONFIG: no such file: {named}")
    path = Path(named) if named else next((cwd / p for p in SEARCH if (cwd / p).is_file()), None)
    if path is not None:
        values, cfg.fusion = read_toml(path)
        cfg.path = path
        fill(values, str(path))
    return cfg


def problems(env: MutableMapping[str, str] | None = None) -> list[str]:
    """Mistakes in the values now in effect, wherever they came from."""
    e = os.environ if env is None else env
    out = [f"{k.env} {why}" for k in KEYS.values() if (v := e.get(k.env)) and (why := problem(k, v))]
    if bool(e.get("SKYWATCH_LAT")) != bool(e.get("SKYWATCH_LON")):
        out.append("station.lat and station.lon must be set together")
    for k in ("SKYWATCH_ALERT_NTFY", "SKYWATCH_ALERT_SLACK", "SKYWATCH_ALERT_DISCORD", "SKYWATCH_ALERT_WEBHOOK"):
        if e.get(k) and not e[k].startswith("https://"):
            out.append(f"{k} must be an https:// address")
    return out


def data_dir() -> str:
    return os.environ.get("SKYWATCH_DATA_DIR") or "data/runtime"


def setting(env: str, default: Any = None) -> Any:
    """An environment variable where empty means unset: the default for a command-line option."""
    return os.environ.get(env) or default
