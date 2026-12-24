"""For whoever runs the server: is it alive, can it do its job, and numbers over time.

* ``GET /healthz``  200 while the process works, 503 if the live engine or the database is stuck. Restart it then.
* ``GET /readyz``   200 while it can do its job. 503 also when ADS-B is missing or the disk is full, which a restart
  does not fix. Lists the checks by name, nothing more, because neither endpoint asks for a login.
* ``GET /metrics``  Prometheus text. With login on, send ``Authorization: Bearer $SKYWATCH_METRICS_TOKEN``
  (or be logged in): node names and traffic counts are nobody else's business.
"""

from __future__ import annotations

import hmac
import os
import shutil
import sqlite3
import time
from pathlib import Path
from typing import Any

from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse, PlainTextResponse

from ... import __version__, metrics
from ...log import get_logger
from . import RouteContext

STALLED_S = 120.0                    # the live engine ticks every second; catching up takes it a few seconds at most
MIN_FREE_BYTES = 100_000_000
log = get_logger("http")


class Measure:
    """Outermost layer: times every request and logs the ones the server failed."""

    def __init__(self, app: Any):
        self.app = app

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        t, status = time.perf_counter(), 500

        async def out(message: Any) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
            await send(message)
        try:
            await self.app(scope, receive, out)
        finally:
            seconds = time.perf_counter() - t
            # the template ("/api/reports/{incident_id}"), so clients cannot create new time series
            route = getattr(scope.get("route"), "path", None) or "none"
            method = scope["method"] if scope["method"] in ("GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS") else "other"
            metrics.HTTP.observe(seconds, method=method, route=route, status=status)
            if status >= 500 and route not in ("/healthz", "/readyz"):
                log.error("request failed", extra={"method": method, "route": route, "status": status, "ms": round(seconds * 1000, 1)})


def _alive(st: Any) -> dict[str, bool]:
    try:
        st.store.meta("health")
        db = True
    except sqlite3.Error:
        db = False
    out = {"database": db}
    if st.engine is not None and st.engine.running:
        out["live_engine"] = time.monotonic() - st.engine.ticked_at < STALLED_S
    return out


def _ready(st: Any) -> dict[str, bool]:
    out = {**_alive(st), "disk_space": shutil.disk_usage(st.data_dir).free > MIN_FREE_BYTES}
    if st.engine is not None and st.engine.adsb_store is not None:
        out["aircraft_data"] = st.engine.covered(time.time())
    return out


def _size(p: Path) -> int:
    try:
        return p.stat().st_size
    except OSError:
        return 0


def _gauges(st: Any) -> str:
    now = time.time()
    jobs = st.jobs.status()
    with st.lock:
        open_ = sum(i.status == "open" for i in st.out.incidents)
        eng = st.engine.status(now) if st.engine is not None else None
        heard = dict(st.engine.heard) if st.engine is not None else {}
    g = [("skywatch_build_info", "Version that is running", [metrics.sample("skywatch_build_info", 1, version=__version__)]),
         ("skywatch_incidents_open", "Incidents in memory waiting for an analyst", [metrics.sample("skywatch_incidents_open", open_)]),
         ("skywatch_investigations_active", "Investigations queued or running",
          [metrics.sample("skywatch_investigations_active", jobs[s], state=s) for s in ("queued", "running")]),
         ("skywatch_check_ok", "Result of each readiness check (1 = good)",
          [metrics.sample("skywatch_check_ok", ok, check=c) for c, ok in _ready(st).items()]),
         ("skywatch_data_free_bytes", "Free space on the data disk",
          [metrics.sample("skywatch_data_free_bytes", shutil.disk_usage(st.data_dir).free)]),
         ("skywatch_database_bytes", "Size of the case database", [metrics.sample("skywatch_database_bytes", _size(st.store.path))])]
    if eng is not None:
        g += [("skywatch_events_pending", "Events waiting for their final decision",
               [metrics.sample("skywatch_events_pending", eng["provisional"])]),
              ("skywatch_decision_lag_seconds", "How far final decisions are behind schedule",
               [metrics.sample("skywatch_decision_lag_seconds", eng["lag_s"])]),
              ("skywatch_node_last_event_timestamp_seconds", "Time of the latest event of each node",
               [metrics.sample("skywatch_node_last_event_timestamp_seconds", t, node=n) for n, t in sorted(heard.items())])]
        if eng["adsb"]["polling"]:
            g += [("skywatch_adsb_silent_seconds", "Time since the last usable ADS-B poll",
                   [metrics.sample("skywatch_adsb_silent_seconds", st.engine.feed_silent_s(now))]),
                  ("skywatch_adsb_aircraft", "Aircraft in the latest poll",
                   [metrics.sample("skywatch_adsb_aircraft", eng["adsb"].get("aircraft", 0))])]
    return "".join(metrics.family(name, "gauge", h, s) for name, h, s in g)


def register(app: Any, ctx: RouteContext) -> None:
    st = ctx.state
    app.add_middleware(Measure)

    def answer(checks: dict[str, bool]) -> JSONResponse:
        ok = all(checks.values())
        return JSONResponse({"ok": ok, "checks": checks}, status_code=200 if ok else 503)

    @app.get("/healthz")
    def healthz() -> JSONResponse:
        return answer(_alive(st))

    @app.get("/readyz")
    def readyz() -> JSONResponse:
        return answer(_ready(st))

    @app.get("/metrics")
    def prometheus(request: Request) -> PlainTextResponse:
        sec = app.state.security
        token = os.environ.get("SKYWATCH_METRICS_TOKEN", "")
        given = request.headers.get("authorization", "")
        if sec.auth and not sec.session(request.cookies.get("sw_session")) and not (
                token and hmac.compare_digest(given.encode(), f"Bearer {token}".encode())):
            raise HTTPException(401, "send 'Authorization: Bearer <SKYWATCH_METRICS_TOKEN>'", headers={"WWW-Authenticate": "Bearer"})
        return PlainTextResponse(metrics.render() + _gauges(st), media_type="text/plain; version=0.0.4; charset=utf-8")
