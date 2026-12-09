"""Time-difference-of-arrival localisation (bold extension #1).

Given the same impulsive/onset feature timed at >=3 synchronised nodes, solve
for the 2D source position (ground-projected) with Gauss-Newton on range
differences. With 2 nodes only a hyperbola is defined; we return None.

Caveats: cheap nodes synced by NTP have ~1-20 ms jitter, i.e. 0.3-7 m of
range-difference error per pair, which is fine for a ground-level drone at
hundreds of metres but degrades fast with altitude and geometry (GDOP).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..geo import from_enu, to_enu


@dataclass
class TdoaFix:
    lat: float
    lon: float
    residual_rms_m: float
    iterations: int


def locate(nodes: list[tuple[float, float]], arrival_times: list[float], c: float = 343.0,
           initial: tuple[float, float] | None = None, iters: int = 50) -> TdoaFix | None:
    if len(nodes) < 3 or len(nodes) != len(arrival_times):
        return None
    lat0 = sum(n[0] for n in nodes) / len(nodes)
    lon0 = sum(n[1] for n in nodes) / len(nodes)
    P = np.array([to_enu(la, lo, lat0, lon0) for la, lo in nodes])
    t = np.asarray(arrival_times, dtype=float)
    ref = int(np.argmin(t))
    others = [i for i in range(len(nodes)) if i != ref]
    dd = (t[others] - t[ref]) * c  # measured range differences

    x = np.array(to_enu(*initial, lat0, lon0)) if initial else P.mean(axis=0) + 1.0
    k = 0
    for k in range(1, iters + 1):  # noqa: B007 - k is reported after the loop
        r = np.linalg.norm(P - x, axis=1) + 1e-9
        f = (r[others] - r[ref]) - dd
        J = (x - P[others]) / r[others, None] - (x - P[ref]) / r[ref]
        step, *_ = np.linalg.lstsq(J, -f, rcond=None)
        x = x + step
        if np.linalg.norm(step) < 1e-3:
            break
    r = np.linalg.norm(P - x, axis=1)
    res = (r[others] - r[ref]) - dd
    lat, lon = from_enu(float(x[0]), float(x[1]), lat0, lon0)
    return TdoaFix(lat, lon, float(np.sqrt(np.mean(res ** 2))), k)
