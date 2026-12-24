"""Analyst dashboard: builds the FastAPI app around a world.

The state lives in ``state.py`` and the endpoints in ``routes/``, one module per subject:

  pages       /, /node, /api/time                  photo        /api/photo/*
  fusion      /api/state, /api/fusion/rerun        osint_desk   /api/osint/{domain,link,archive,media,post}
  reports     /api/investigate, /api/reports,      osint_case   /api/osint/case
              /api/feedback                        node         /api/node/event

Smaller modules there document themselves; ``/api/docs`` lists every endpoint.

Bind to 127.0.0.1 by default. Analyst login (token sessions, CSRF) is on whenever the dashboard
is served beyond loopback; rate limiting, same-origin checks and the audit log are always on.
See dashboard/security.py and the threat model.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException

from ..fusion.matcher import FusionParams
from .jobs import InvestigationJobs
from .state import State

STATIC = Path(__file__).parent / "static"


def _is_image(data: bytes) -> bool:
    """JPEG, PNG or WebP by magic bytes (a bare RIFF header could be WAV or AVI)."""
    return data[:3] == b"\xff\xd8\xff" or data[:8] == b"\x89PNG\r\n\x1a\n" or (data[:4] == b"RIFF" and data[8:12] == b"WEBP")


def _incident(state: State, incident_id: str):
    inc = state.find_incident(incident_id)
    if inc is None:
        raise HTTPException(404, f"no incident {incident_id}")
    return inc


def create_app(world: Any, params: FusionParams | None = None, data_dir: str | Path = "data/runtime",
               brain_kind: str | None = None, auth: bool | None = None, read_only: bool = False) -> FastAPI:
    """``auth``: require analyst login (token sessions + CSRF). None reads $SKYWATCH_AUTH ("1" = on).
    ``read_only``: a demo anyone may open. It shows a recorded or synthetic session and refuses every change.
    Same-origin checks, rate limiting and the audit log are always on (dashboard/security.py)."""
    from .security import Security, install
    if read_only and getattr(world, "name", None) == "live":
        raise ValueError("read-only mode shows a recording; live mode has to accept sensor data")
    state = State(world, params or FusionParams(), Path(data_dir), read_only)
    state.refresh_derived()
    app = FastAPI(title="SKYWATCH", docs_url="/api/docs")
    app.state.sky = state
    from starlette.middleware.gzip import GZipMiddleware
    app.add_middleware(GZipMiddleware, minimum_size=2000, compresslevel=3)   # live mode reloads a few MB of JSON regularly
    if auth is None:
        auth = os.environ.get("SKYWATCH_AUTH", "") == "1"
    install(app, Security(state.data_dir, auth, signing_key=state.signing_key, read_only=read_only))
    from .autoinvest import AutoConfig, AutoInvestigator
    state.jobs = InvestigationJobs(state, brain_kind)
    state.auto = AutoInvestigator(state, brain_kind, AutoConfig.from_env())
    if state.engine is not None:
        state.auto.consider(state.engine.closed_incidents(), True)

    from fastapi.staticfiles import StaticFiles

    from .routes import RouteContext, register_all
    app.mount("/static", StaticFiles(directory=STATIC), name="static")  # UI extensions live in static/ext/
    register_all(app, RouteContext(state, brain_kind, state.data_dir, lambda i: _incident(state, i), _is_image))
    return app
