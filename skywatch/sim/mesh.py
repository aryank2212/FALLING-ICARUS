"""A dense, GPS-timed micro-mesh on top of a synthetic scenario, for TDOA (#11).

The base scenario's nodes are kilometres apart: a 400 m-audible drone is heard by one of them at
most, so there is nothing to localise. Here four extra nodes with GPS-PPS timing ring node-A at
``ring_m``; low-flying hidden objects near node-A produce sharp-feature onsets (propeller and rotor
transients, every ``feature_every_s``) heard by every mesh node within range, timed to
``onset_sigma_s``. Truth positions are kept for scoring, never shown to fusion or the agent.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

from ..geo import destination, haversine_m
from ..models import AcousticEvent, Station
from .synthetic import Scenario, generate

HEAR_M = {"drone": 450.0, "helicopter": 2500.0}


@dataclass
class MeshScenario:
    scenario: Scenario
    truth: dict[str, tuple[float, float, float]] = field(default_factory=dict)   # onset group id -> (t, lat, lon)


def generate_mesh(seed: int = 7, ring_m: float = 250.0, onset_sigma_s: float = 0.001, feature_every_s: float = 20.0,
                  n_drones_near: int = 4, duration_s: float = 3600.0) -> MeshScenario:
    sc = generate(seed=seed, duration_s=duration_s)
    rng = random.Random(seed * 101 + 3)
    a = next(s for s in sc.stations if s.node_id == "node-A")
    mesh = [Station(f"mesh-{k}", *destination(a.lat, a.lon, k * 90.0, ring_m), 2.0) for k in range(4)]
    sc.stations.extend(mesh)
    pps = [a, *mesh]
    c = 331.3 * math.sqrt(1 + sc.context["weather"]["temp_c"] / 273.15)
    # make sure some drones fly through the mesh (the base generator scatters them over all nodes)
    from .synthetic import _line_track
    for i in range(n_drones_near):
        tr = _line_track(rng, f"meshdrone{i}", "", "B6", a.lat, a.lon, 0.2, rng.uniform(6, 15), rng.uniform(30, 90),
                         sc.t0 + rng.uniform(300, duration_s - 300), half_span=120, step=2)
        sc.hidden_tracks.append(tr)
    truth: dict[str, tuple[float, float, float]] = {}
    n = 0
    for tr in sc.hidden_tracks:
        cls = "drone" if tr.category == "B6" else "helicopter"
        t = tr.t_start + rng.uniform(0, feature_every_s)
        while t < tr.t_end:
            pos = tr.position_at(t)
            if pos:
                heard = [s for s in pps if math.hypot(haversine_m(s.lat, s.lon, pos[0], pos[1]), pos[2] - s.alt_m) < HEAR_M[cls]]
                if len(heard) >= 2:
                    n += 1
                    gid = f"onset-{n:04d}"
                    truth[gid] = (t, pos[0], pos[1])
                    for s in heard:
                        r = math.hypot(haversine_m(s.lat, s.lon, pos[0], pos[1]), pos[2] - s.alt_m)
                        t_on = t + r / c + rng.gauss(0, onset_sigma_s)
                        sc.events.append(AcousticEvent(
                            f"{s.node_id}-on-{n:04d}", s.node_id, round(t_on + 1.0, 3), {cls: 0.7, "bird": 0.3}, 12.0, 2.0,
                            None, 15.0, None, f"unknown:{cls}:{tr.icao24}", t_onset=round(t_on, 4), onset_sigma_s=onset_sigma_s))
            t += feature_every_s
    sc.events.sort(key=lambda e: e.t_obs)
    return MeshScenario(sc, truth)


def score(ms: MeshScenario, fixes: list) -> dict:
    """Localisation error of each fix against the truth of the onset group it came from."""
    errs, covered = [], 0
    for f in fixes:
        gid = "onset-" + f.event_ids[0].rsplit("-", 1)[-1]
        if gid in ms.truth:
            _, la, lo = ms.truth[gid]
            e = haversine_m(f.lat, f.lon, la, lo)
            errs.append(e)
            covered += e <= f.ellipse_a_m
    errs.sort()
    groups3 = sum(1 for g in ms.truth if sum(ev.event_id.endswith(g[-4:]) and ev.t_onset is not None
                                             for ev in ms.scenario.events) >= 3)
    return {"onset_groups": len(ms.truth), "groups_with_3plus_nodes": groups3, "fixes": len(fixes),
            "median_error_m": round(errs[len(errs) // 2], 1) if errs else None,
            "p90_error_m": round(errs[int(0.9 * (len(errs) - 1))], 1) if errs else None,
            "inside_95pct_ellipse": round(covered / len(errs), 3) if errs else None}
