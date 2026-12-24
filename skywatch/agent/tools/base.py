"""Tool registry, argument validation, and the context tools run in.

Tools are read-only. There is deliberately no tool that moves a sensor,
contacts anyone, or acts on the world.
"""

from __future__ import annotations

import inspect
import json
import os
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol
from urllib.parse import urlparse

import httpx

from ...models import AcousticEvent, Station, Track

ALLOWED_HOSTS = {
    "api.adsbdb.com",               # aircraft registry (public)
    "api.open-meteo.com",           # weather (free, no key)
    "archive-api.open-meteo.com",
    "overpass-api.de",              # OpenStreetMap
    "nominatim.openstreetmap.org",  # OSM geocoding (photo mode; <= 1 req/s per usage policy)
    "api.adsb.lol", "api.airplanes.live", "opensky-network.org",
}

# Parallel tool calls must not hammer free public APIs: at most this many requests in flight per
# host, across every case in the process (Overpass, for one, gives each IP 2 slots).
HOST_CONCURRENCY = 2
_host_slots: dict[str, threading.BoundedSemaphore] = {}
_host_slots_lock = threading.Lock()


def host_slot(host: str) -> threading.BoundedSemaphore:
    with _host_slots_lock:
        slot = _host_slots.get(host)
        if slot is None:
            slot = _host_slots[host] = threading.BoundedSemaphore(HOST_CONCURRENCY)
        return slot


class World(Protocol):
    stations: list[Station]
    tracks: list[Track]
    events: list[AcousticEvent]
    context: dict[str, Any]


@dataclass
class ToolContext:
    world: Any
    fusion: Any                      # pipeline.FusionOutput
    offline: bool = True
    http: httpx.Client | None = None
    case_id: str = ""                # scopes the rerun cache (tools/__init__.py)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    def get_json(self, url: str, params: dict[str, Any] | None = None, data: str | None = None) -> Any:
        host = urlparse(url).hostname or ""
        if host not in ALLOWED_HOSTS:
            raise PermissionError(f"host {host!r} is not on the allowlist")
        with self._lock:  # parallel tool calls share one client; create it once
            if self.http is None:
                self.http = httpx.Client(timeout=12.0, headers={"User-Agent": "skywatch/0.1 (passive airspace research)"},
                                         follow_redirects=False)
            http = self.http
        with host_slot(host):
            r = http.post(url, data={"data": data}) if data is not None else http.get(url, params=params)
        r.raise_for_status()
        if len(r.content) > 2_000_000:
            raise ValueError("response too large")
        return r.json()


@dataclass
class ToolResult:
    data: Any
    grade: str
    origin: str
    images: list[dict[str, str]] = field(default_factory=list)  # [{"label", "mime", "b64"}] shown to vision brains


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    fn: Callable[..., ToolResult]
    grade: str = "C"
    # True only for tools that read without changing case state, so calls requested together may
    # run at the same time (agent/budget.py). Anything else runs alone, in request order.
    parallel_safe: bool = False

    def spec(self) -> dict[str, Any]:
        return {"name": self.name, "description": self.description, "parameters": self.parameters}


def obj(props: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {"type": "object", "properties": props, "required": required}


_TYPES: dict[str, type | tuple[type, ...]] = {"string": str, "number": (int, float), "integer": int, "boolean": bool,
                                              "array": list, "object": dict}


def validate_args(schema: dict[str, Any], args: Any) -> list[str]:
    """Minimal JSON-schema check: required keys, types, numeric bounds, enums, no extras."""
    errs: list[str] = []
    if not isinstance(args, dict):
        return ["arguments must be an object"]
    props = schema.get("properties", {})
    for k in schema.get("required", []):
        if k not in args:
            errs.append(f"missing required argument '{k}'")
    for k, v in args.items():
        if k not in props:
            errs.append(f"unexpected argument '{k}'")
            continue
        p = props[k]
        t = _TYPES.get(p.get("type", ""), object)
        if p.get("type") == "number" and isinstance(v, bool) or not isinstance(v, t):
            errs.append(f"'{k}' must be {p.get('type')}")
            continue
        if "enum" in p and v not in p["enum"]:
            errs.append(f"'{k}' must be one of {p['enum']}")
        if isinstance(v, (int, float)):
            if "minimum" in p and v < p["minimum"]:
                errs.append(f"'{k}' must be >= {p['minimum']}")
            if "maximum" in p and v > p["maximum"]:
                errs.append(f"'{k}' must be <= {p['maximum']}")
        if p.get("type") == "array" and isinstance(v, list) and "items" in p and p["items"].get("type") == "object":
            for i, item in enumerate(v):
                errs += [f"{k}[{i}]: {e}" for e in validate_args(p["items"], item)]
    return errs


def call_key(tool: Tool, args: dict[str, Any]) -> str:
    """Identity of a call: defaults filled in and 25 == 25.0, so equivalent calls share one key."""
    fn = inspect.unwrap(tool.fn)
    full = {k: p.default for k, p in inspect.signature(fn).parameters.items()
            if p.default is not inspect.Parameter.empty and k != "ctx"}
    full.update(args)
    norm = {k: float(v) if isinstance(v, int) and not isinstance(v, bool) else v for k, v in full.items()}
    return f"{tool.name} {json.dumps(norm, sort_keys=True, default=str)}"


def offline_default() -> bool:
    return os.environ.get("SKYWATCH_OFFLINE", "1") != "0"


@dataclass
class Registry:
    tools: dict[str, Tool] = field(default_factory=dict)

    def add(self, t: Tool) -> None:
        self.tools[t.name] = t

    def specs(self) -> list[dict[str, Any]]:
        return [t.spec() for t in self.tools.values()]
