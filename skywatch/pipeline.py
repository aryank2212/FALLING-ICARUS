"""End-to-end fusion pipeline: events + tracks -> matches, chains, incidents."""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from typing import Any

from .fusion.anomaly import Incident, build_incidents
from .fusion.assignment import resolve
from .fusion.association import associate
from .fusion.calibration import NodeCalibration, estimate_offsets
from .fusion.chaining import Chain, build_chains
from .fusion.gnss import GnssReport, InterferenceCell, check_track, interference_map
from .fusion.joint import joint_redecide
from .fusion.matcher import Candidate, FusionParams, MatchResult, decide, score_event
from .fusion.tdoa_fusion import TdoaFixOut, find_fixes
from .models import AcousticEvent, Station, Track


@dataclass
class FusionOutput:
    params: FusionParams
    stations: list[Station]
    results: list[MatchResult]
    chains: list[Chain]
    incidents: list[Incident]
    calibration: dict[str, NodeCalibration]
    gnss: list[GnssReport]
    interference: list[InterferenceCell]
    latency_ms: dict[str, float] = field(default_factory=dict)
    # raw per-node clock evidence (total offset, std error) even when too weak to apply; feeds clock_prior
    clock_evidence: dict[str, NodeCalibration] = field(default_factory=dict)
    tdoa_fixes: list[TdoaFixOut] = field(default_factory=list)   # onset-timed localisation (fusion/tdoa_fusion.py)
    scored: dict[str, tuple[AcousticEvent, list[Candidate]]] = field(default_factory=dict, repr=False)

    def result_for(self, event_id: str) -> MatchResult | None:
        return next((r for r in self.results if r.event_id == event_id), None)

    def to_dict(self) -> dict[str, Any]:
        return {
            "params": self.params.to_dict(),
            "stations": [s.to_dict() for s in self.stations],
            "results": [r.to_dict() for r in self.results],
            "chains": [c.to_dict() for c in self.chains],
            "incidents": [i.to_dict() for i in self.incidents],
            "calibration": {k: v.to_dict() for k, v in self.calibration.items()},
            "gnss": [g.to_dict() for g in self.gnss if g.flags],
            "interference": [c.__dict__ for c in self.interference],
            "latency_ms": self.latency_ms,
            "tdoa_fixes": [f.to_dict() for f in self.tdoa_fixes],
        }


def _match_all(events: list[AcousticEvent], stations: dict[str, Station], tracks: list[Track],
               p: FusionParams) -> tuple[list[MatchResult], list[float], dict[str, tuple[AcousticEvent, list[Candidate]]]]:
    out, lat, scored = [], [], {}
    for ev in events:
        st = stations.get(ev.node_id)
        if st is None:
            continue
        t = time.perf_counter()
        cands = score_event(ev, st, tracks, p)
        if not p.joint_association:
            out.append(decide(ev, cands, p))
        lat.append((time.perf_counter() - t) * 1000)
        scored[ev.event_id] = (ev, cands)
    if p.joint_association or p.joint_weight or p.one_to_one:
        t = time.perf_counter()
        out = redecide(scored, p)
        if lat:  # spread the (small) global step over the events it served
            extra = (time.perf_counter() - t) * 1000 / len(lat)
            lat = [x + extra for x in lat]
    return out, lat, scored


def redecide(scored: dict[str, tuple[AcousticEvent, list[Candidate]]], p: FusionParams) -> list[MatchResult]:
    """Re-run only the decision stage with new thresholds/priors (no geometry)."""
    if p.joint_association:
        return associate(scored, p)
    out = joint_redecide(scored, p, decide) if p.joint_weight else [decide(ev, cands, p) for ev, cands in scored.values()]
    return resolve(scored, out, p, decide) if p.one_to_one else out


LIVE_CONTEXT_S = 900.0   # an event only competes for passes with events heard around the same time


def decide_live(scored: dict[str, tuple[AcousticEvent, list[Candidate]]], results: list[MatchResult], event_id: str,
                p: FusionParams) -> MatchResult:
    """Decide one new event in live mode, updating ``results`` in place. With joint association it is
    weighed together with the node's recent events, and an earlier event whose decision changes
    (because the new one fits its aircraft better) is replaced. ``scored`` must hold the new event."""
    ev, cands = scored[event_id]
    if not p.joint_association:
        new = decide(ev, cands, p)
    else:
        near = {k: v for k, v in scored.items()
                if v[0].node_id == ev.node_id and abs(v[0].t_obs - ev.t_obs) <= LIVE_CONTEXT_S}
        again = {r.event_id: r for r in associate(near, p)}
        new = again.pop(event_id)
        for i, r in enumerate(results):
            n = again.get(r.event_id)
            if n is not None and (n.status, n.icao24) != (r.status, r.icao24):
                results[i] = n
    results.append(new)
    return new


def run_fusion(stations: list[Station], tracks: list[Track], events: list[AcousticEvent],
               params: FusionParams | None = None, calibrate: bool = True,
               calibration_rounds: int = 2, weather: dict[str, Any] | None = None,
               initial_offsets: dict[str, float] | None = None) -> FusionOutput:
    """``weather`` (temp_c, wind_speed_mps, wind_from_deg) makes the sound-speed model use the
    observed temperature and wind along each source->node path (FusionParams.with_weather)."""
    p = (params or FusionParams()).with_weather(weather)
    stations = copy.deepcopy(stations)
    st_map = {s.node_id: s for s in stations}
    calib: dict[str, NodeCalibration] = {}
    for node, off in (initial_offsets or {}).items():   # persistent clock priors (fusion/clock_prior.py)
        if node in st_map:
            st_map[node].clock_offset_s = off

    results, lat, scored = _match_all(events, st_map, tracks, p)
    if calibrate:
        for _ in range(calibration_rounds):
            new = estimate_offsets(results)
            if not new:
                break
            for node, c in new.items():
                st_map[node].clock_offset_s = round(st_map[node].clock_offset_s + c.clock_offset_s, 3)
                calib[node] = NodeCalibration(node, c.n_passes, st_map[node].clock_offset_s, c.std_error_s, c.residual_spread_s)
            results, lat, scored = _match_all(events, st_map, tracks, p)

    evidence = {n: NodeCalibration(n, c.n_passes, round(st_map[n].clock_offset_s + c.clock_offset_s, 3), c.std_error_s,
                                   c.residual_spread_s)
                for n, c in estimate_offsets(results, min_passes=2, significance=0.0).items()}
    ev_map = {e.event_id: e for e in events}
    tr_map = {t.icao24: t for t in tracks}
    window = (min(e.t_obs for e in events), max(e.t_obs for e in events)) if events else None
    chains = build_chains(results, tr_map, stations, p, window)
    incidents = build_incidents(results, ev_map, st_map)
    gnss = [check_track(t) for t in tracks]
    interference = interference_map(tracks)
    lat_sorted = sorted(lat) or [0.0]
    latency = {"per_event_mean": round(sum(lat_sorted) / len(lat_sorted), 3),
               "per_event_p95": round(lat_sorted[int(0.95 * (len(lat_sorted) - 1))], 3)}
    return FusionOutput(p, stations, results, chains, incidents, calib, gnss, interference, latency_ms=latency,
                        scored=scored, clock_evidence=evidence,
                        tdoa_fixes=find_fixes(events, st_map, p.c) if any(e.t_onset is not None for e in events) else [])
