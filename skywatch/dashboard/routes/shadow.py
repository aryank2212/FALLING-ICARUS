"""`POST /api/desk/shadow`: shadow-measurement check for the verification desk."""

from __future__ import annotations

import datetime as dt
from typing import Any

from fastapi import HTTPException
from pydantic import BaseModel, Field

from . import RouteContext

Pt = tuple[float, float]


class ShadowReq(BaseModel):
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)
    time: dt.datetime
    # either direct measurements ...
    shadow_azimuth_deg: float | None = Field(default=None, ge=0, le=360)
    sun_elevation_deg: float | None = None
    # ... or points marked on the image (pixels, y down)
    object_base: Pt | None = None
    object_top: Pt | None = None
    shadow_tip: Pt | None = None
    ref_a: Pt | None = None
    ref_b: Pt | None = None
    ref_bearing_deg: float | None = Field(default=None, ge=0, le=360)
    az_tol_deg: float = Field(default=10.0, gt=0, le=90)
    el_tol_deg: float = Field(default=5.0, gt=0, le=45)


def register(app: Any, ctx: RouteContext) -> None:
    from ...imaging.shadow import check, measure

    @app.post("/api/desk/shadow")
    def shadow(req: ShadowReq) -> dict[str, Any]:
        if req.time.tzinfo is None:
            raise HTTPException(400, "time needs a timezone (e.g. ...Z)")
        az, el, m = req.shadow_azimuth_deg, req.sun_elevation_deg, None
        try:
            if req.object_base and req.shadow_tip:
                m = measure(req.object_base, req.shadow_tip, object_top=req.object_top,
                            ref_a=req.ref_a, ref_b=req.ref_b, ref_bearing_deg=req.ref_bearing_deg)
                az = az if az is not None else m.shadow_azimuth_deg
                el = el if el is not None else m.sun_elevation_deg
            r = check(req.lat, req.lon, req.time, shadow_azimuth_deg=az, sun_elevation_deg=el,
                      az_tol_deg=req.az_tol_deg, el_tol_deg=req.el_tol_deg)
        except ValueError as e:
            raise HTTPException(400, str(e)) from None
        if m is not None:
            r["measurement"] = {"shadow_azimuth_deg": m.shadow_azimuth_deg,
                                "sun_elevation_deg": m.sun_elevation_deg, "shadow_ratio": m.shadow_ratio}
        return r
