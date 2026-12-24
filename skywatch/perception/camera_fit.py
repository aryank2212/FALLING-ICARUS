"""Work out where a fixed camera points from things whose place in the sky is known.

Each sighting is a pixel plus one or more directions it could be: a point the operator identified (the sun,
an aircraft by its address, a surveyed landmark), or a detected aircraft with every ADS-B aircraft that was
nearby at that moment. A coarse search over heading, elevation and field of view finds the pointing that
explains the most sightings, so wrongly paired ones are outvoted, and least squares then refines it.

The result says how well it fits (``sigma_deg``), which is what matching uses as pointing uncertainty.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..fusion.crossmodal import CameraModel, sky_position
from ..models import Station, Track

INLIER_DEG = 4.0
COARSE_DEG = 8.0
FOVS = (40.0, 50.0, 60.0, 70.0, 80.0, 95.0, 110.0)
MIN_SIGMA_DEG = 1.5


class FitError(ValueError):
    pass


@dataclass
class Sighting:
    x: float                                  # pixels right of the frame centre, as a fraction of the frame width
    y: float                                  # pixels below the frame centre, as a fraction of the frame width
    directions: list[tuple[float, float]]     # possible (azimuth, elevation)


@dataclass
class Fit:
    camera: CameraModel
    used: int
    total: int
    rms_deg: float


def _enu(az: float, el: float) -> tuple[float, float, float]:
    a, e = math.radians(az), math.radians(el)
    return math.cos(e) * math.sin(a), math.cos(e) * math.cos(a), math.sin(e)


def _rays(xy: np.ndarray, heading: float, elev: float, roll: float, hfov: float) -> np.ndarray:
    """Unit east/north/up vectors of pixels (same geometry as CameraModel.direction)."""
    f = 0.5 / math.tan(math.radians(hfov) / 2)
    r, e, a = math.radians(roll), math.radians(elev), math.radians(heading)
    x = xy[:, 0] * math.cos(r) - xy[:, 1] * math.sin(r)
    y = xy[:, 0] * math.sin(r) + xy[:, 1] * math.cos(r)
    ahead, up = f * math.cos(e) + y * math.sin(e), f * math.sin(e) - y * math.cos(e)
    v = np.stack([x * math.cos(a) + ahead * math.sin(a), -x * math.sin(a) + ahead * math.cos(a), up], 1)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def fit(sightings: list[Sighting], width_px: int, hfov_deg: float | None = None, min_used: int = 2) -> Fit:
    """Raises FitError when the sightings do not pin the camera down."""
    need = max(min_used, 2 if hfov_deg else 3)
    s = [x for x in sightings if x.directions]
    if len(s) < need:
        raise FitError(f"need at least {need} usable sightings, have {len(s)}")
    xy = np.array([(q.x, q.y) for q in s])
    owner = np.array([i for i, q in enumerate(s) for _ in q.directions])
    dirs = np.array([_enu(*d) for q in s for d in q.directions])

    def errors(p: tuple[float, float, float, float]) -> np.ndarray:
        """Angle from each sighting to the closest thing it could be."""
        cos = np.einsum("ij,ij->i", _rays(xy, *p)[owner], dirs)
        best = np.full(len(s), -1.0)
        np.maximum.at(best, owner, cos)
        return np.degrees(np.arccos(np.clip(best, -1, 1)))

    trials = []
    for hfov in (hfov_deg,) if hfov_deg else FOVS:
        for el in range(-5, 91, 5):
            for az in range(0, 360, 5):
                e = errors((az, el, 0.0, hfov))
                near = e < COARSE_DEG
                trials.append((int(near.sum()), -float(e[near].mean()) if near.any() else -99.0, (float(az), float(el), 0.0, float(hfov))))
    trials.sort(reverse=True)
    refined = []
    for _, _, p in trials[:12]:
        q = _refine(p, xy, s, owner, dirs, hfov_deg is None)
        e = errors(q)
        refined.append((int((e < INLIER_DEG).sum()), -float(np.sqrt(np.mean(e[e < INLIER_DEG] ** 2))) if (e < INLIER_DEG).any() else -99.0, q))
    refined.sort(reverse=True)
    used, neg_rms, p = refined[0]
    if used < need or used < 0.5 * len(s):
        raise FitError(f"no pointing explains the sightings: the best one fits {used} of {len(s)}")
    axis = np.array(_enu(p[0], p[1]))
    for n, _, q in trials:   # another, clearly different pointing that explains nearly as much?
        if n < 0.8 * used:
            break
        if math.degrees(math.acos(max(-1.0, min(1.0, float(axis @ np.array(_enu(q[0], q[1]))))))) > 25:
            raise FitError("the sightings also fit a very different pointing; add some from other parts of the frame")
    good = errors(p) < INLIER_DEG
    spread = float(np.linalg.norm(xy[good].max(0) - xy[good].min(0)))
    if spread < 0.15:
        raise FitError("the sightings are too close together in the frame; add some from other parts of it")
    dof = max(1, 2 * used - (3 if hfov_deg else 4))
    rms = float(np.sqrt((errors(p)[good] ** 2).sum() / dof))
    cam = CameraModel(round(p[0] % 360, 2), round(p[3], 2), width_px, round(p[1], 2), round(p[2], 2), round(max(MIN_SIGMA_DEG, 1.5 * rms), 2))
    return Fit(cam, used, len(s), round(rms, 2))


def _refine(p0: tuple[float, float, float, float], xy: np.ndarray, s: list[Sighting], owner: np.ndarray, dirs: np.ndarray,
            free_fov: bool) -> tuple[float, float, float, float]:
    """Gauss-Newton on the sightings near the current pointing, with a weak pull towards a level camera."""
    p = np.array(p0)
    n = 4 if free_fov else 3
    for step in range(25):
        rays = _rays(xy, *p)
        cos = np.einsum("ij,ij->i", rays[owner], dirs)
        pick = np.array([np.flatnonzero(owner == i)[np.argmax(cos[owner == i])] for i in range(len(s))])
        ok = np.degrees(np.arccos(np.clip(cos[pick], -1, 1))) < (COARSE_DEG if step < 8 else INLIER_DEG)
        if ok.sum() < 2:
            break
        target = dirs[pick][ok]
        res = np.append((rays[ok] - target).ravel(), math.radians(p[2]) * 0.02)
        jac = np.zeros((len(res), n))
        for k in range(n):
            q = p.copy()
            q[k] += 0.01
            jac[:, k] = (np.append((_rays(xy[ok], *q) - target).ravel(), math.radians(q[2]) * 0.02) - res) / 0.01
        delta = np.linalg.lstsq(jac, -res, rcond=1e-6)[0]
        delta = np.clip(delta, -5, 5)
        p[:n] += delta
        p[1], p[2], p[3] = np.clip(p[1], -20, 90), np.clip(p[2], -45, 45), np.clip(p[3], 20, 130)
        if np.abs(delta).max() < 1e-4:
            break
    return float(p[0]), float(p[1]), float(p[2]), float(p[3])


def from_detections(events: Iterable[Any], st: Station, tracks_at: Callable[[float], list[Track]], max_range_m: float = 15_000.0
                    ) -> tuple[list[Sighting], int]:
    """Sightings from stored frames with exactly one aircraft in them. Returns (sightings, frame width)."""
    out, width = [], 0
    for ev in events:
        c = ev.camera
        if ev.node_id != st.node_id or not c or not c.get("size"):
            continue
        boxes = [d["box_xyxy"] for d in c.get("detections") or [] if d["label"] == "aircraft"]
        if len(boxes) != 1:
            continue
        w, h = c["size"]
        width = max(width, w)
        t = c["t"] - st.clock_offset_s
        sky = [p for tr in tracks_at(t) if tr.points and tr.t_start - 10 <= t <= tr.t_end + 10 and (p := sky_position(tr, st, t))]
        x0, y0, x1, y1 = boxes[0]
        out.append(Sighting(((x0 + x1) / 2 - w / 2) / w, ((y0 + y1) / 2 - h / 2) / w,
                            [(az, el) for az, el, r in sky if el > 2 and r <= max_range_m]))
    return out, width
