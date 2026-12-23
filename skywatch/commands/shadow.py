"""`skywatch shadow`: check a measured shadow against the sun for a claimed time and place."""

from __future__ import annotations

import argparse
import datetime as dt
import json


def _time(s: str) -> dt.datetime:
    t = dt.datetime.fromisoformat(s.replace("Z", "+00:00"))
    if t.tzinfo is None:
        raise argparse.ArgumentTypeError("time needs a timezone, e.g. 2026-06-01T14:30:00+02:00 or ...Z")
    return t


def run(a: argparse.Namespace) -> int:
    from ..imaging.shadow import check
    try:
        r = check(a.lat, a.lon, a.time, shadow_azimuth_deg=a.shadow_az, sun_elevation_deg=a.elevation,
                  az_tol_deg=a.az_tol, el_tol_deg=a.el_tol)
    except ValueError as e:
        print(f"error: {e}")
        return 2
    if a.json:
        print(json.dumps(r, indent=2))
        return 0
    exp = r["expected"]
    print(f"expected sun: azimuth {exp['azimuth_deg']}°, elevation {exp['elevation_deg']}°, "
          f"shadow points {exp['shadow_azimuth_deg']}°")
    print(f"delta: azimuth {r['delta']['azimuth_deg']}°, elevation {r['delta']['elevation_deg']}°")
    print(r["verdict"])
    for w in r["matching_windows_utc"]:
        print(f"  fits {w['from']} .. {w['to']}")
    return 0 if r["consistent"] else 1


def register(sub) -> None:
    p = sub.add_parser("shadow", help="check a shadow's direction/length against a claimed time and place")
    p.add_argument("--lat", type=float, required=True)
    p.add_argument("--lon", type=float, required=True)
    p.add_argument("--time", type=_time, required=True, help="ISO 8601 with timezone")
    p.add_argument("--shadow-az", type=float, help="compass direction the shadow points, degrees")
    p.add_argument("--elevation", type=float, help="sun elevation implied by shadow length, degrees")
    p.add_argument("--az-tol", type=float, default=10.0)
    p.add_argument("--el-tol", type=float, default=5.0)
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=run)
