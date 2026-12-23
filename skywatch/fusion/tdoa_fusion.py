"""Onset-timed events -> TDOA fixes with error ellipses (#11).

Loudness peaks are too broad to localise anything. Nodes with precise time (GPS-PPS, ~1 ms) can
also report the *onset* of a sharp feature (a propeller transient, a rotor slap) as ``t_onset``.
The same feature heard at three or more such nodes fixes the source position on the ground
(`tdoa.locate`). This module:

1. groups onset events across nodes: each other node's onset must fall within the light-of-sound
   window ``distance(nodes) / c`` of the anchor (plus timing noise), one event per node;
2. solves each group and keeps fixes whose residual is consistent with the timing noise;
3. derives a 95% error ellipse from the solver's geometry (covariance ``s_r^2 (J^T J)^-1``,
   ``s_r = c * onset_sigma * sqrt(2)``), so a fix outside the mesh shows its real, long ellipse.

Height is solved too but is weakly observable with a near-flat mesh, so it carries a prior and the
reported ellipse is the ground (east, north) block of the full covariance, which includes the height
uncertainty. Ignoring height (a 2-D solve) biased fixes by tens of metres in the mesh study and made the
ellipses badly overconfident (6% coverage); with it, 95-100% of truths fall inside the 95% ellipse.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from ..geo import from_enu, haversine_m, to_enu
from ..models import AcousticEvent, Station

CHI2_95_2D = 2.4477   # sqrt of the 95% chi-square quantile for 2 dof


@dataclass
class TdoaFixOut:
    t: float
    lat: float
    lon: float
    residual_rms_m: float
    nodes: list[str]
    event_ids: list[str]
    ellipse_a_m: float        # semi-major axis, 95%
    ellipse_b_m: float        # semi-minor axis, 95%
    ellipse_bearing_deg: float  # direction of the major axis, clockwise from north
    gdop: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _solve(nodes: list[tuple[float, float, float]], times: list[float], c: float, sigma_r: float,
           height_prior_m: float, iters: int = 60) -> tuple[np.ndarray, np.ndarray, float, int] | None:
    """Gauss-Newton on range differences for (east, north, up). Height is weakly observable with a
    near-flat mesh, so it gets a Gaussian prior (mean ``height_prior_m``, sd ``height_prior_m``) and is
    kept >= 0. Returns (position ENU, 3x3 covariance, residual rms, reference index)."""
    lat0 = sum(n[0] for n in nodes) / len(nodes)
    lon0 = sum(n[1] for n in nodes) / len(nodes)
    P = np.array([[*to_enu(la, lo, lat0, lon0), al] for la, lo, al in nodes])
    t = np.asarray(times)
    ref = int(np.argmin(t))
    others = [i for i in range(len(nodes)) if i != ref]
    dd = (t[others] - t[ref]) * c
    x = np.array([*P[:, :2].mean(axis=0), height_prior_m]) + np.array([1.0, 1.0, 0.0])
    w_prior = (sigma_r / max(height_prior_m, 1.0)) ** 2   # prior strength relative to one measurement
    J = np.zeros((len(others), 3))
    for _ in range(iters):
        r = np.linalg.norm(P - x, axis=1) + 1e-9
        f = (r[others] - r[ref]) - dd
        J = (x - P[others]) / r[others, None] - (x - P[ref]) / r[ref]
        A = J.T @ J + np.diag([0.0, 0.0, w_prior])
        g = J.T @ f + np.array([0.0, 0.0, w_prior * (x[2] - height_prior_m)])
        try:
            step = -np.linalg.solve(A, g)
        except np.linalg.LinAlgError:
            return None
        x = x + step
        x[2] = max(x[2], 0.0)
        if np.linalg.norm(step) < 1e-3:
            break
    r = np.linalg.norm(P - x, axis=1)
    res = (r[others] - r[ref]) - dd
    try:
        cov = sigma_r ** 2 * np.linalg.inv(J.T @ J + np.diag([0.0, 0.0, w_prior]))
    except np.linalg.LinAlgError:
        return None
    return x, cov, float(np.sqrt(np.mean(res ** 2))), ref


def _ellipse(cov_xy: np.ndarray, sigma_r: float) -> tuple[float, float, float, float]:
    w, v = np.linalg.eigh(cov_xy)
    w = np.clip(w, 0, None)
    a, b = CHI2_95_2D * math.sqrt(w[1]), CHI2_95_2D * math.sqrt(w[0])
    gdop = math.sqrt(float(np.trace(cov_xy))) / sigma_r if sigma_r else float("inf")
    return a, b, math.degrees(math.atan2(v[0, 1], v[1, 1])) % 180, gdop


def find_fixes(events: list[AcousticEvent], stations: dict[str, Station], c: float = 343.0,
               min_nodes: int = 3, max_ellipse_m: float = 2000.0, height_prior_m: float = 60.0) -> list[TdoaFixOut]:
    onset = sorted((e for e in events if e.t_onset is not None and e.node_id in stations),
                   key=lambda e: e.t_onset or 0.0)
    used: set[str] = set()
    fixes: list[TdoaFixOut] = []
    for i, a in enumerate(onset):
        if a.event_id in used:
            continue
        sa = stations[a.node_id]
        ta = (a.t_onset or 0.0) - sa.clock_offset_s
        group: dict[str, tuple[AcousticEvent, float]] = {a.node_id: (a, ta)}
        for b in onset[i + 1:]:
            sb = stations[b.node_id]
            tb = (b.t_onset or 0.0) - sb.clock_offset_s
            if tb - ta > 5.0:          # nothing further apart than a few km of sound travel matters
                break
            if b.event_id in used or b.node_id in group:
                continue
            window = haversine_m(sa.lat, sa.lon, sb.lat, sb.lon) / c + 4 * math.hypot(a.onset_sigma_s, b.onset_sigma_s)
            if abs(tb - ta) <= window:
                group[b.node_id] = (b, tb)
        if len(group) < min_nodes:
            continue
        ids = sorted(group)
        nodes = [(stations[n].lat, stations[n].lon, stations[n].alt_m) for n in ids]
        times = [group[n][1] for n in ids]
        sigma = max(group[n][0].onset_sigma_s for n in ids)
        sigma_r = c * sigma * math.sqrt(2)
        sol = _solve(nodes, times, c, sigma_r, height_prior_m)
        if sol is None:
            continue
        x, cov, rms, ref = sol
        if rms > 4 * sigma_r + 1.0:
            continue                    # the onsets do not come from one point source
        a_m, b_m, brg, gdop = _ellipse(cov[:2, :2], sigma_r)
        if not math.isfinite(a_m) or a_m > max_ellipse_m:
            continue
        lat0 = sum(n[0] for n in nodes) / len(nodes)
        lon0 = sum(n[1] for n in nodes) / len(nodes)
        flat, flon = from_enu(float(x[0]), float(x[1]), lat0, lon0)
        for n in ids:
            used.add(group[n][0].event_id)
        t_emit = min(times) - min(math.hypot(haversine_m(flat, flon, nd[0], nd[1]), x[2] - nd[2]) for nd in nodes) / c
        fixes.append(TdoaFixOut(round(t_emit, 3), round(flat, 6), round(flon, 6), round(rms, 2), ids,
                                [group[n][0].event_id for n in ids], round(a_m, 1), round(b_m, 1), round(brg, 1), round(gdop, 2)))
    return fixes
