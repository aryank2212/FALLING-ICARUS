"""Shadow-measurement check: does a shadow in a photo agree with a claimed time and place?

The analyst marks, on the image:

* the base and the top of a vertical object (pole, wall edge, person-free post), and the tip
  of its shadow on flat ground, which gives the sun elevation when the image is close to
  overhead (satellite, drone nadir) or the analyst has rectified the ground plane, and
* two points on a reference line whose compass bearing they measured on a map (a road
  edge, a building wall), which turns the shadow's image direction into a compass azimuth.

Either measurement can be entered directly instead. The result compares the implied sun
position with :func:`skywatch.imaging.sun.solar_position` for the claim and lists the
times on the claimed date when the shadow would look like this, so a mismatch comes with
a concrete alternative rather than just "inconsistent".

This tests places and times, never people: the object is any vertical structure.
Limits: oblique ground-level photos distort both angle and length (perspective); in that
case enter only the azimuth, measured against a reference line lying on the same ground
plane, and treat the elevation as unknown. See docs/limitations.md.
"""

from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass

from .sun import solar_position

Point = tuple[float, float]  # image pixels, x right, y DOWN (as in every image format)


@dataclass(frozen=True)
class ShadowMeasurement:
    shadow_azimuth_deg: float | None   # compass direction the shadow points (from object base to tip)
    sun_elevation_deg: float | None    # from shadow length / object height
    shadow_ratio: float | None         # shadow length per unit object height


def _bearing_img(a: Point, b: Point) -> float:
    """Clockwise angle of the vector a->b in the image, 0 = image up."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    if dx == 0 and dy == 0:
        raise ValueError("the two points must differ")
    return math.degrees(math.atan2(dx, -dy)) % 360


def measure(object_base: Point, shadow_tip: Point, *, object_top: Point | None = None,
            object_height_px: float | None = None, ref_a: Point | None = None,
            ref_b: Point | None = None, ref_bearing_deg: float | None = None) -> ShadowMeasurement:
    """Turn marked image points into a sun azimuth/elevation estimate.

    The reference line runs from ``ref_a`` to ``ref_b`` and points along ``ref_bearing_deg``
    (compass, clockwise from true north). Without it the azimuth is unknown. The object height
    comes from ``object_top`` (same image scale as the shadow, so overhead or rectified only)
    or ``object_height_px``.
    """
    shadow_len = math.dist(object_base, shadow_tip)
    if shadow_len == 0:
        raise ValueError("shadow tip equals object base")
    az = None
    if ref_a is not None and ref_b is not None and ref_bearing_deg is not None:
        offset = ref_bearing_deg - _bearing_img(ref_a, ref_b)
        az = round((_bearing_img(object_base, shadow_tip) + offset) % 360, 2)
    h = object_height_px if object_height_px is not None else (
        math.dist(object_base, object_top) if object_top is not None else None)
    if h is not None and h <= 0:
        raise ValueError("object height must be positive")
    ratio = shadow_len / h if h else None
    elev = round(math.degrees(math.atan2(1.0, ratio)), 2) if ratio else None
    return ShadowMeasurement(az, elev, round(ratio, 3) if ratio else None)


def _ang(a: float, b: float) -> float:
    return abs((a - b + 180) % 360 - 180)


def check(lat: float, lon: float, when: dt.datetime, *, shadow_azimuth_deg: float | None = None,
          sun_elevation_deg: float | None = None, az_tol_deg: float = 10.0, el_tol_deg: float = 5.0,
          step_min: int = 2) -> dict:
    """Compare a measured shadow with the sun for a claimed place and time (timezone-aware)."""
    if shadow_azimuth_deg is None and sun_elevation_deg is None:
        raise ValueError("give a shadow azimuth, a sun elevation, or both")
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise ValueError("lat/lon out of range")
    if sun_elevation_deg is not None and not 0 < sun_elevation_deg < 90:
        raise ValueError("a shadow implies a sun elevation between 0 and 90 degrees")
    sp = solar_position(lat, lon, when)

    def fits(p: dict) -> tuple[bool, float | None, float | None]:
        if not p["daylight"] or float(p["elevation_deg"] or 0) <= 0:
            return False, None, None
        da = _ang(float(p["shadow_azimuth_deg"]), shadow_azimuth_deg) if shadow_azimuth_deg is not None else None
        de = abs(float(p["elevation_deg"]) - sun_elevation_deg) if sun_elevation_deg is not None else None
        ok = (da is None or da <= az_tol_deg) and (de is None or de <= el_tol_deg)
        return ok, da, de

    ok, da, de = fits(sp)
    # every window on the claimed (UTC) date where the measured shadow would fit
    day = when.astimezone(dt.UTC).replace(hour=0, minute=0, second=0, microsecond=0)
    windows: list[dict] = []
    best: tuple[float, dt.datetime] | None = None
    run: list[dt.datetime] = []
    for i in range(0, 24 * 60, step_min):
        t = day + dt.timedelta(minutes=i)
        f, a, e = fits(solar_position(lat, lon, t))
        if a is not None or e is not None:
            score = (a or 0) / az_tol_deg + (e or 0) / el_tol_deg
            if best is None or score < best[0]:
                best = (score, t)
        if f:
            run.append(t)
        elif run:
            windows.append({"from": run[0].isoformat(), "to": run[-1].isoformat()})
            run = []
    if run:
        windows.append({"from": run[0].isoformat(), "to": run[-1].isoformat()})
    if not sp["daylight"]:
        verdict = "inconsistent: the sun is below the horizon at the claimed time"
    elif ok:
        verdict = "consistent with the claimed time and place"
    elif windows:
        verdict = "inconsistent at the claimed time; consistent at other times that day (see windows)"
    else:
        verdict = "inconsistent: no time on the claimed date matches at this place"
    return {
        "claim": {"lat": lat, "lon": lon, "time": when.astimezone(dt.UTC).isoformat()},
        "measured": {"shadow_azimuth_deg": shadow_azimuth_deg, "sun_elevation_deg": sun_elevation_deg},
        "expected": sp,
        "delta": {"azimuth_deg": None if da is None else round(da, 2),
                  "elevation_deg": None if de is None else round(de, 2)},
        "tolerance": {"azimuth_deg": az_tol_deg, "elevation_deg": el_tol_deg},
        "consistent": ok,
        "verdict": verdict,
        "matching_windows_utc": windows,
        "best_fit_utc": best[1].isoformat() if best else None,
        "caveats": [
            "Azimuth needs a reference line of known compass bearing on the same ground plane.",
            "Elevation from length is only valid on overhead or rectified imagery and flat ground.",
            "A match is necessary, not sufficient: the same shadow recurs on other dates and places.",
        ],
    }
