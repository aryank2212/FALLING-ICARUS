import json
import threading
from dataclasses import replace
from typing import Any

from . import local, web
from .base import Registry, Tool, ToolContext, ToolResult, validate_args


def cached(t: Tool) -> Tool:
    """Per-case tool-result cache (#26). Brains often repeat a call (same tool, same arguments) while
    they reason; within one investigation the answer cannot change, so it is served from the case's
    cache instead of hitting a rate-limited public API again. The cache lives on the ToolContext, so
    it dies with the case and is never shared between cases. Errors are not cached. Equal calls running in
    parallel make one request: the others wait for it."""
    def fn(ctx: ToolContext, **kw: Any) -> ToolResult:
        key = (t.name, json.dumps(kw, sort_keys=True, default=str))
        with ctx._lock:
            store = ctx.__dict__.setdefault("_tool_cache", {})
            in_flight = ctx.__dict__.setdefault("_tool_cache_locks", {}).setdefault(key, threading.Lock())
        with in_flight:
            if key in store:
                with ctx._lock:
                    ctx.__dict__["_tool_cache_hits"] = ctx.__dict__.get("_tool_cache_hits", 0) + 1
                return store[key]
            res = t.fn(ctx, **kw)
            store[key] = res
            return res
    return replace(t, fn=fn)


def default_registry() -> Registry:
    reg = Registry()
    for t in local.tools() + web.tools():
        reg.add(cached(t))
    return reg


__all__ = ["Registry", "Tool", "ToolContext", "ToolResult", "validate_args", "default_registry", "cached"]
