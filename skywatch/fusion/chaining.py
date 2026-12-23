"""Multi-station chaining.

A match at station A predicts when the same aircraft should be heard at
station B. A consistent second detection raises confidence; a predicted but
missing detection is recorded (it is weak evidence, since audibility is noisy).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from ..models import Station, Track
from .matcher import FusionParams, MatchResult, audibility
from .sound_delay import closest_approach


@dataclass
class PredictedArrival:
    node_id: str
    icao24: str
    t_heard: float
    cpa_range_m: float
    p_audible: float


@dataclass
class Chain:
    icao24: str
    callsign: str
    stations: list[str]
    event_ids: list[str]
    per_station_confidence: list[float]
    combined_confidence: float
    missed_predictions: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def predict_arrivals(track: Track, stations: list[Station], p: FusionParams,
                     min_p_audible: float = 0.3) -> list[PredictedArrival]:
    out = []
    for st in stations:
        cpa = closest_approach(track, st, p.c)
        if cpa is None:
            continue
        pa = audibility(cpa.range_m, track.expected_class, p)
        if pa >= min_p_audible:
            out.append(PredictedArrival(st.node_id, track.icao24, cpa.t_heard, cpa.range_m, round(pa, 3)))
    return sorted(out, key=lambda a: a.t_heard)


def build_chains(results: list[MatchResult], tracks: dict[str, Track], stations: list[Station],
                 p: FusionParams, observed_window: tuple[float, float] | None = None) -> list[Chain]:
    by_track: dict[str, list[MatchResult]] = {}
    for r in results:
        if r.status == "matched" and r.icao24:
            by_track.setdefault(r.icao24, []).append(r)
    chains = []
    for icao, rs in by_track.items():
        # keep the best match per station
        best: dict[str, MatchResult] = {}
        for r in rs:
            if r.node_id not in best or r.confidence > best[r.node_id].confidence:
                best[r.node_id] = r
        confs = [best[n].confidence for n in best]
        miss = 1.0
        for c in confs:
            miss *= (1.0 - c)
        combined = 1.0 - miss
        missed = []
        tr = tracks.get(icao)
        if tr is not None:
            for a in predict_arrivals(tr, stations, p, min_p_audible=0.8):
                in_window = observed_window is None or observed_window[0] <= a.t_heard <= observed_window[1]
                if a.node_id not in best and in_window:
                    missed.append(a.node_id)
        chains.append(Chain(icao, rs[0].callsign or "", sorted(best), [best[n].event_id for n in sorted(best)],
                            [round(best[n].confidence, 4) for n in sorted(best)], round(combined, 4), missed))
        if len(best) >= 2:
            for r in best.values():
                r.notes[:] = [n for n in r.notes if not n.startswith("chained across ")]  # rebuilt, not added again
                r.notes.append(f"chained across {len(best)} stations; combined confidence {combined:.3f}")
    return sorted(chains, key=lambda c: -len(c.stations))
