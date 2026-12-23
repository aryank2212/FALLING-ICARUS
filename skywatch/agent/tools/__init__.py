import functools
import threading
import time
from collections import OrderedDict
from dataclasses import replace
from datetime import UTC, datetime
from typing import Any

from . import local, web
from .base import Registry, Tool, ToolContext, ToolResult, call_key, validate_args

RERUN_TTL_S = 3600.0
RERUN_MAX = 512


class RerunCache:
    """Web results kept for an hour across reruns of the *same* case, so pressing "Investigate" again does not
    refetch from rate-limited public APIs. Never shared between cases. A served entry says when it was
    fetched, because the report's source log must not pass off an old answer as a fresh one."""

    def __init__(self, ttl_s: float = RERUN_TTL_S, max_entries: int = RERUN_MAX):
        self.ttl_s, self.max_entries = ttl_s, max_entries
        self._d: OrderedDict[tuple[str, str], tuple[float, ToolResult]] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, case_id: str, key: str) -> ToolResult | None:
        with self._lock:
            hit = self._d.get((case_id, key))
            if hit is None:
                return None
            at, res = hit
            if time.time() - at > self.ttl_s:
                del self._d[(case_id, key)]
                return None
        stamp = datetime.fromtimestamp(at, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        return replace(res, origin=f"{res.origin} (cached, fetched {stamp})")

    def put(self, case_id: str, key: str, res: ToolResult) -> None:
        with self._lock:
            self._d[(case_id, key)] = (time.time(), res)
            self._d.move_to_end((case_id, key))
            while len(self._d) > self.max_entries:
                self._d.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._d.clear()


RERUNS = RerunCache()


def cached(t: Tool, across_reruns: bool = False) -> Tool:
    """Per-case tool-result cache (#26). Brains often repeat a call (same tool, same arguments) while
    they reason; within one investigation the answer cannot change, so it is served from the case's
    cache instead of hitting a rate-limited public API again. The cache lives on the ToolContext, so
    it dies with the case and is never shared between cases. Errors are not cached. Equal calls running in
    parallel make one request: the others wait for it. With
    ``across_reruns`` an online result is also kept in :data:`RERUNS` for the next run of the same case."""
    @functools.wraps(t.fn)
    def fn(ctx: ToolContext, **kw: Any) -> ToolResult:
        key = call_key(t, kw)
        with ctx._lock:
            store = ctx.__dict__.setdefault("_tool_cache", {})
            in_flight = ctx.__dict__.setdefault("_tool_cache_locks", {}).setdefault(key, threading.Lock())
        with in_flight:
            if key in store:
                with ctx._lock:
                    ctx.__dict__["_tool_cache_hits"] = ctx.__dict__.get("_tool_cache_hits", 0) + 1
                return store[key]
            rerun = across_reruns and not ctx.offline and bool(ctx.case_id)
            res = RERUNS.get(ctx.case_id, key) if rerun else None
            if res is None:
                res = t.fn(ctx, **kw)
                if rerun:
                    RERUNS.put(ctx.case_id, key, res)
            store[key] = res
            return res
    return replace(t, fn=fn)


def default_registry() -> Registry:
    reg = Registry()
    for t in local.tools():   # answers depend on the current fusion run: never kept across reruns
        reg.add(cached(t))
    for t in web.tools():
        reg.add(cached(t, across_reruns=True))
    return reg


__all__ = ["RERUNS", "Registry", "RerunCache", "Tool", "ToolContext", "ToolResult", "cached", "call_key", "default_registry",
           "validate_args"]
