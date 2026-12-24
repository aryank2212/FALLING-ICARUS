"""GNSS interference over time: is degradation a moment, a trend, or a pattern?

Jamming and spoofing show up in ADS-B as aircraft reporting low navigation integrity
(NIC/NACp) or kinematically impossible positions. :func:`interference_map` answers *where*;
this answers *when*: per time bin, how many aircraft were seen, how many reported degraded
integrity, how many had a kinematic flag, and which map cells were affected. Exported as
CSV or JSON for a timeline chart or another tool.

Aggregate counts about aircraft navigation data only; no individual is involved.
"""

from __future__ import annotations

import csv
import io
import math
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field

from ..models import Track
from .gnss import check_track

KINEMATIC = ("position_jump", "overspeed", "vertical_jump", "speed_mismatch")


@dataclass
class InterferenceBin:
    t_start: float
    t_end: float
    aircraft: int
    degraded: int                   # aircraft with low NIC/NACp in this bin
    kinematic: int                  # aircraft with an impossible-motion flag in this bin
    fraction_degraded: float
    cells: list[tuple[float, float]] = field(default_factory=list)  # centres of cells with degraded reports


def _low(p) -> bool:
    return (p.nic is not None and p.nic <= 3) or (p.nacp is not None and p.nacp <= 4)


def interference_timeseries(tracks: Iterable[Track], bin_s: float = 300.0, cell_deg: float = 0.1,
                            t0: float | None = None, t1: float | None = None) -> list[InterferenceBin]:
    tracks = list(tracks)
    ts = [p.t for tr in tracks for p in tr.points]
    if not ts:
        return []
    lo = t0 if t0 is not None else min(ts)
    hi = t1 if t1 is not None else max(ts)
    if hi <= lo or bin_s <= 0:
        return []
    nb = max(1, math.ceil((hi - lo) / bin_s))
    seen: dict[int, set[str]] = defaultdict(set)
    bad: dict[int, set[str]] = defaultdict(set)
    kin: dict[int, set[str]] = defaultdict(set)
    cells: dict[int, set[tuple[int, int]]] = defaultdict(set)

    def idx(t: float) -> int | None:
        if t < lo or t > hi:
            return None
        return min(nb - 1, int((t - lo) // bin_s))

    for tr in tracks:
        for p in tr.points:
            i = idx(p.t)
            if i is None:
                continue
            seen[i].add(tr.icao24)
            if _low(p):
                bad[i].add(tr.icao24)
                cells[i].add((math.floor(p.lat / cell_deg), math.floor(p.lon / cell_deg)))
        for f in check_track(tr).flags:
            if f.kind in KINEMATIC:
                i = idx(f.t)
                if i is not None:
                    kin[i].add(tr.icao24)
    out = []
    for i in range(nb):
        n = len(seen[i])
        out.append(InterferenceBin(
            t_start=lo + i * bin_s, t_end=min(hi, lo + (i + 1) * bin_s), aircraft=n, degraded=len(bad[i]),
            kinematic=len(kin[i]), fraction_degraded=round(len(bad[i]) / n, 3) if n else 0.0,
            cells=sorted(((a + 0.5) * cell_deg, (b + 0.5) * cell_deg) for a, b in cells[i])))
    return out


def episodes(bins: list[InterferenceBin], min_fraction: float = 0.15, min_aircraft: int = 3) -> list[dict]:
    """Merge consecutive bins above threshold into episodes (start, end, peak fraction)."""
    eps: list[dict] = []
    cur: dict | None = None
    for b in bins:
        hot = b.degraded >= min_aircraft and b.fraction_degraded >= min_fraction
        if hot and cur is None:
            cur = {"t_start": b.t_start, "t_end": b.t_end, "peak_fraction": b.fraction_degraded, "peak_degraded": b.degraded}
        elif hot and cur is not None:
            cur["t_end"] = b.t_end
            cur["peak_fraction"] = max(cur["peak_fraction"], b.fraction_degraded)
            cur["peak_degraded"] = max(cur["peak_degraded"], b.degraded)
        elif cur is not None:
            eps.append(cur)
            cur = None
    if cur is not None:
        eps.append(cur)
    return eps


def to_csv(bins: list[InterferenceBin]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["t_start", "t_end", "aircraft", "degraded", "kinematic", "fraction_degraded", "cells"])
    for b in bins:
        w.writerow([f"{b.t_start:.0f}", f"{b.t_end:.0f}", b.aircraft, b.degraded, b.kinematic, b.fraction_degraded,
                    ";".join(f"{la:.2f}/{lo:.2f}" for la, lo in b.cells)])
    return buf.getvalue()


def to_json(bins: list[InterferenceBin]) -> dict:
    return {"bins": [asdict(b) for b in bins], "episodes": episodes(bins)}
