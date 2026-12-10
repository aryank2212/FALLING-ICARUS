"""`GET /api/export.geojson` and `GET /api/export.kml` for the current dashboard state."""

from __future__ import annotations

from typing import Any

from fastapi import HTTPException
from fastapi.responses import JSONResponse, Response

from . import RouteContext

_LAYERS = {"nodes", "tracks", "incidents", "interference", "tdoa"}


def register(app: Any, ctx: RouteContext) -> None:
    from ...export import build_geojson, geojson_to_kml

    def _fc(t0: float | None, t1: float | None, layers: str | None) -> dict:
        want = set(layers.split(",")) if layers else None
        if want and not want <= _LAYERS:
            raise HTTPException(400, f"unknown layer(s): {sorted(want - _LAYERS)}")
        with ctx.state.lock:
            return build_geojson(ctx.state.world, ctx.state.out, t0=t0, t1=t1, layers=want)

    @app.get("/api/export.geojson")
    def export_geojson(t0: float | None = None, t1: float | None = None, layers: str | None = None) -> JSONResponse:
        return JSONResponse(_fc(t0, t1, layers), media_type="application/geo+json",
                            headers={"Content-Disposition": 'attachment; filename="skywatch.geojson"'})

    @app.get("/api/export.kml")
    def export_kml(t0: float | None = None, t1: float | None = None, layers: str | None = None) -> Response:
        return Response(geojson_to_kml(_fc(t0, t1, layers)), media_type="application/vnd.google-earth.kml+xml",
                        headers={"Content-Disposition": 'attachment; filename="skywatch.kml"'})
