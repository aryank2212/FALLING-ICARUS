"""Unidentified event triage.

Unknown events (aircraft-like sound, no plausible ADS-B match) are grouped
into incidents. Detections at different stations that are consistent with a
single physically plausible source corroborate each other, raising priority.
Incidents are what the investigation agent receives.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from ..geo import haversine_m
from ..models import AcousticEvent, Station
from .matcher import MatchResult

# generous upper bounds on ground speed, m/s, used for corroboration plausibility
MAX_SPEED = {"jet": 320.0, "prop": 140.0, "helicopter": 90.0, "drone": 45.0}
# generous radius within which each class can be heard by a node (m)
HEAR_RADIUS = {"jet": 18_000.0, "prop": 9_000.0, "helicopter": 10_000.0, "drone": 600.0}


@dataclass
class Incident:
    incident_id: str
    event_ids: list[str]
    node_ids: list[str]
    t_first: float
    t_last: float
    acoustic_class: str
    max_p_unknown: float
    corroborated: bool
    priority: float
    lat: float
    lon: float
    status: str = "open"            # open | confirmed | rejected (set by the analyst)
    analyst_notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_incidents(results: list[MatchResult], events: dict[str, AcousticEvent],
                    stations: dict[str, Station], window_s: float = 240.0) -> list[Incident]:
    unknown = sorted((r for r in results if r.status == "unknown"),
                     key=lambda r: events[r.event_id].t_obs)
    groups: list[list[MatchResult]] = []
    for r in unknown:
        ev, st = events[r.event_id], stations[r.node_id]
        placed = False
        for g in groups:
            last = g[-1]
            lev, lst = events[last.event_id], stations[last.node_id]
            dt = abs((ev.t_obs - st.clock_offset_s) - (lev.t_obs - lst.clock_offset_s))
            if dt > window_s or r.acoustic_class != last.acoustic_class:
                continue
            if r.node_id == last.node_id:
                # same node: repeated detections of a loitering source
                if dt <= 120.0:
                    g.append(r)
                    placed = True
                    break
                continue
            dist = haversine_m(st.lat, st.lon, lst.lat, lst.lon)
            vmax = MAX_SPEED.get(r.acoustic_class, 320.0)
            # the source must be able to travel between the two stations' hearing areas
            hear = HEAR_RADIUS.get(r.acoustic_class, 10_000.0)
            if dist - 2 * hear <= vmax * max(dt, 1.0):
                g.append(r)
                placed = True
                break
        if not placed:
            groups.append([r])

    incidents = []
    for i, g in enumerate(groups):
        evs = [events[r.event_id] for r in g]
        nodes = sorted({r.node_id for r in g})
        corroborated = len(nodes) >= 2
        pu = max(r.p_unknown for r in g)
        pa = max(r.p_aircraft for r in g)
        priority = round(min(1.0, pu * pa * (1.3 if corroborated else 1.0) + 0.05 * (len(g) - 1)), 3)
        lat = sum(stations[n].lat for n in nodes) / len(nodes)
        lon = sum(stations[n].lon for n in nodes) / len(nodes)
        incidents.append(Incident(
            incident_id=f"INC-{i + 1:04d}", event_ids=[r.event_id for r in g], node_ids=nodes,
            t_first=min(e.t_obs for e in evs), t_last=max(e.t_obs for e in evs),
            acoustic_class=g[0].acoustic_class, max_p_unknown=round(pu, 4), corroborated=corroborated,
            priority=priority, lat=lat, lon=lon))
    return sorted(incidents, key=lambda x: -x.priority)
