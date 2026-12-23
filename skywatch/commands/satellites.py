"""`skywatch satellites`: which satellites were (or will be) overhead at a place and time (#57).

    skywatch satellites --lat 28.61 --lon 77.21                      # imaging sats overhead now
    skywatch satellites --lat 28.61 --lon 77.21 --at 2024-05-12T09:30:00Z --window 2
    skywatch satellites --lat 52.37 --lon 4.90 --group active --min-elev 30 --json

Element sets come from CelesTrak (keyless). "Overhead" is a chance to observe, not proof of imaging.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json


def _time(s: str) -> dt.datetime:
    t = dt.datetime.fromisoformat(s.replace("Z", "+00:00"))
    return t if t.tzinfo else t.replace(tzinfo=dt.UTC)


def run(a: argparse.Namespace) -> int:
    from ..osint.satellites import investigate
    when = a.at or dt.datetime.now(dt.UTC)
    r = investigate(a.lat, a.lon, when, window_h=a.window, group=a.group, min_elevation_deg=a.min_elev,
                    cache_dir=a.cache)
    d = r.to_dict()
    if a.json:
        print(json.dumps(d, indent=2))
        return 0
    if r.errors:
        print("errors:", "; ".join(r.errors))
        return 2
    print(f"{r.n_satellites} satellites (CelesTrak {a.group}) · {a.lat:.4f},{a.lon:.4f} · {when.astimezone(dt.UTC):%Y-%m-%d %H:%M UTC}")
    print(f"\nabove {a.min_elev:.0f}° at that moment ({len(r.overhead)}):")
    for o in r.overhead[:15]:
        kind = "GEO" if o["altitude_km"] > 20000 else "LEO"
        print(f"  {o['name']:<24} el {o['max_elevation_deg']:>4.0f}°  az {o['az_at_culmination_deg']:>5.0f}°  "
              f"{o['altitude_km']:>7.0f} km {kind}  {o['group']}")
    if a.window > 0:
        print(f"\nLEO passes within ±{a.window:g} h ({len(r.passes)}), soonest first:")
        for o in r.passes[:20]:
            print(f"  {o['rise_utc'][11:16]}–{o['set_utc'][11:16]}  {o['name']:<24} max el {o['max_elevation_deg']:>4.0f}°  "
                  f"{o['altitude_km']:>6.0f} km  {o['group']}")
    print(f"\n{r.note}")
    return 0


def register(sub) -> None:
    from ..config import data_dir
    p = sub.add_parser("satellites", help="which satellites are overhead at a place and time (CelesTrak + SGP4)")
    p.add_argument("--lat", type=float, required=True)
    p.add_argument("--lon", type=float, required=True)
    p.add_argument("--at", type=_time, help="UTC instant (ISO 8601); default now")
    p.add_argument("--window", type=float, default=0.0, help="also list LEO passes within +-N hours")
    p.add_argument("--group", default="imaging", help="CelesTrak group(s), comma-separated; 'imaging' = resource,planet,spire")
    p.add_argument("--min-elev", type=float, default=20.0, help="minimum elevation in degrees")
    p.add_argument("--cache", default=f"{data_dir()}/tle", help="TLE cache directory")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=run)
