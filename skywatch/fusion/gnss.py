"""GNSS spoofing / jamming monitor (bold extension #2).

Flags ADS-B tracks whose reported positions are physically implausible, and
maps zones where many unrelated aircraft report degraded navigation
integrity at the same time (a jamming signature). Uses only data aircraft
broadcast publicly. Output is an alert for a human, not a determination.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from typing import Any

from ..geo import haversine_m
from ..models import Track

CATEGORY_MAX_GS = {"A1": 120.0, "A2": 200.0, "A3": 300.0, "A4": 300.0, "A5": 320.0,
                   "A6": 400.0, "A7": 90.0, "B6": 50.0}
DEFAULT_MAX_GS = 340.0
MAX_VRATE = 150.0  # m/s; far beyond any civil aircraft


@dataclass
class GnssFlag:
    t: float
    kind: str  # position_jump | speed_mismatch | overspeed | vertical_jump | low_integrity
    detail: str


@dataclass
class GnssReport:
    icao24: str
    callsign: str
    n_points: int
    flags: list[GnssFlag] = field(default_factory=list)
    plausibility: float = 1.0  # 1 = fully plausible, 0 = almost certainly bad data

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def check_track(tr: Track) -> GnssReport:
    rep = GnssReport(tr.icao24, tr.callsign, len(tr.points))
    vmax = CATEGORY_MAX_GS.get(tr.category, DEFAULT_MAX_GS)
    pts = tr.points
    for p in pts:
        if p.gs_mps is not None and p.gs_mps > vmax * 1.15:
            rep.flags.append(GnssFlag(p.t, "overspeed", f"reported {p.gs_mps:.0f} m/s > {vmax:.0f} m/s for category {tr.category or '?'}"))
        if (p.nic is not None and p.nic <= 3) or (p.nacp is not None and p.nacp <= 4):
            rep.flags.append(GnssFlag(p.t, "low_integrity", f"NIC={p.nic} NACp={p.nacp}"))
    for a, b in zip(pts, pts[1:]):
        dt = b.t - a.t
        if dt <= 0:
            continue
        d = haversine_m(a.lat, a.lon, b.lat, b.lon)
        implied = d / dt
        reported = max(a.gs_mps or 0.0, b.gs_mps or 0.0)
        if implied > max(vmax * 1.5, reported * 1.5 + 60.0):
            rep.flags.append(GnssFlag(b.t, "position_jump", f"moved {d / 1000:.1f} km in {dt:.0f} s ({implied:.0f} m/s)"))
        elif reported > 30 and dt >= 10 and abs(implied - reported) > max(0.35 * reported, 40.0):
            rep.flags.append(GnssFlag(b.t, "speed_mismatch", f"position-derived {implied:.0f} m/s vs reported {reported:.0f} m/s"))
        if abs(b.alt_m - a.alt_m) / dt > MAX_VRATE:
            rep.flags.append(GnssFlag(b.t, "vertical_jump", f"{b.alt_m - a.alt_m:.0f} m in {dt:.0f} s"))
    # Low integrity says "the aircraft's own GNSS is unhappy" (often jamming), not
    # "this position is fake", so it is capped; kinematic violations dominate.
    weights = {"position_jump": 0.35, "overspeed": 0.25, "vertical_jump": 0.3, "speed_mismatch": 0.1}
    penalty = sum(weights.get(f.kind, 0.0) for f in rep.flags)
    n_low = sum(f.kind == "low_integrity" for f in rep.flags)
    penalty += min(0.2, 0.2 * n_low / max(len(pts), 1) * 2)
    rep.plausibility = round(math.exp(-penalty), 3)
    # collapse repeated low-integrity flags into one summary flag
    if n_low > 1:
        first = next(f for f in rep.flags if f.kind == "low_integrity")
        rep.flags = [f for f in rep.flags if f.kind != "low_integrity"]
        rep.flags.append(GnssFlag(first.t, "low_integrity", f"{n_low}/{len(pts)} reports with degraded integrity ({first.detail})"))
    return rep


@dataclass
class InterferenceCell:
    lat: float
    lon: float
    n_aircraft_degraded: int
    n_aircraft_total: int
    fraction: float


def interference_map(tracks: Iterable[Track], cell_deg: float = 0.1, min_aircraft: int = 3,
                     min_fraction: float = 0.5) -> list[InterferenceCell]:
    seen: dict[tuple[int, int], set[str]] = defaultdict(set)
    bad: dict[tuple[int, int], set[str]] = defaultdict(set)
    for tr in tracks:
        for p in tr.points:
            key = (math.floor(p.lat / cell_deg), math.floor(p.lon / cell_deg))
            seen[key].add(tr.icao24)
            if (p.nic is not None and p.nic <= 3) or (p.nacp is not None and p.nacp <= 4):
                bad[key].add(tr.icao24)
    out = []
    for key, ac in bad.items():
        frac = len(ac) / len(seen[key])
        if len(ac) >= min_aircraft and frac >= min_fraction:
            out.append(InterferenceCell((key[0] + 0.5) * cell_deg, (key[1] + 0.5) * cell_deg, len(ac), len(seen[key]), round(frac, 3)))
    return sorted(out, key=lambda c: -c.n_aircraft_degraded)
