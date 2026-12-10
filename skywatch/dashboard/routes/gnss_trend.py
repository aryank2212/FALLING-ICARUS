"""`GET /api/gnss/timeseries` (JSON) and `GET /api/gnss/timeseries.csv`."""

from __future__ import annotations

from typing import Any

from fastapi import Query
from fastapi.responses import PlainTextResponse

from . import RouteContext


def register(app: Any, ctx: RouteContext) -> None:
    from ...fusion.gnss_timeseries import interference_timeseries, to_csv, to_json

    def _bins(bin_s: float):
        with ctx.state.lock:
            return interference_timeseries(list(ctx.state.world.tracks), bin_s=bin_s)

    @app.get("/api/gnss/timeseries")
    def gnss_ts(bin_s: float = Query(300.0, ge=30, le=86_400)) -> dict:
        return to_json(_bins(bin_s))

    @app.get("/api/gnss/timeseries.csv")
    def gnss_ts_csv(bin_s: float = Query(300.0, ge=30, le=86_400)) -> PlainTextResponse:
        return PlainTextResponse(to_csv(_bins(bin_s)), media_type="text/csv",
                                 headers={"Content-Disposition": 'attachment; filename="gnss_interference.csv"'})
