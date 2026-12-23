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


def same_source(r: MatchResult, last: MatchResult, events: dict[str, AcousticEvent],
                stations: dict[str, Station], window_s: float = 240.0) -> bool:
    """Could one physically plausible source explain ``r`` and ``last`` (an incident's latest event)?"""
    ev, st = events[r.event_id], stations[r.node_id]
    lev, lst = events[last.event_id], stations[last.node_id]
    dt = abs((ev.t_obs - st.clock_offset_s) - (lev.t_obs - lst.clock_offset_s))
    if dt > window_s or r.acoustic_class != last.acoustic_class:
        return False
    if r.node_id == last.node_id:
        return dt <= 120.0  # same node: repeated detections of a loitering source
    dist = haversine_m(st.lat, st.lon, lst.lat, lst.lon)
    vmax = MAX_SPEED.get(r.acoustic_class, 320.0)
    # the source must be able to travel between the two stations' hearing areas
    hear = HEAR_RADIUS.get(r.acoustic_class, 10_000.0)
    return dist - 2 * hear <= vmax * max(dt, 1.0)


def make_incident(incident_id: str, g: list[MatchResult], events: dict[str, AcousticEvent],
                  stations: dict[str, Station]) -> Incident:
    """Summarise one group of unknown events (in time order) as an incident."""
    evs = [events[r.event_id] for r in g]
    nodes = sorted({r.node_id for r in g})
    corroborated = len(nodes) >= 2
    pu = max(r.p_unknown for r in g)
    pa = max(r.p_aircraft for r in g)
    priority = round(min(1.0, pu * pa * (1.3 if corroborated else 1.0) + 0.05 * (len(g) - 1)), 3)
    lat = sum(stations[n].lat for n in nodes) / len(nodes)
    lon = sum(stations[n].lon for n in nodes) / len(nodes)
    return Incident(
        incident_id=incident_id, event_ids=[r.event_id for r in g], node_ids=nodes,
        t_first=min(e.t_obs for e in evs), t_last=max(e.t_obs for e in evs),
        acoustic_class=g[0].acoustic_class, max_p_unknown=round(pu, 4), corroborated=corroborated,
        priority=priority, lat=lat, lon=lon)


def build_incidents(results: list[MatchResult], events: dict[str, AcousticEvent],
                    stations: dict[str, Station], window_s: float = 240.0) -> list[Incident]:
    unknown = sorted((r for r in results if r.status == "unknown"),
                     key=lambda r: events[r.event_id].t_obs)
    groups: list[list[MatchResult]] = []
    for r in unknown:
        g = next((g for g in groups if same_source(r, g[-1], events, stations, window_s)), None)
        if g is None:
            groups.append([r])
        else:
            g.append(r)
    incidents = [make_incident(f"INC-{i + 1:04d}", g, events, stations) for i, g in enumerate(groups)]
    return sorted(incidents, key=lambda x: -x.priority)


class IncidentIds:
    """Keeps incident IDs attached to their events when a replay regroups them.

    ``build_incidents`` numbers groups by position, so a threshold change would hand an ID that an
    analyst, a report or an alert already refers to over to a different incident. The first grouping
    keeps its positional IDs; afterwards a group keeps the ID of the earliest of its events that had
    one, and new groups get numbers never used before.
    """

    def __init__(self) -> None:
        self._by_event: dict[str, str] = {}
        self._used: set[str] = set()
        self._next = 1

    def assign(self, incidents: list[Incident]) -> None:
        taken: set[str] = set()
        for inc in sorted(incidents, key=lambda i: i.t_first):
            known = (self._by_event.get(e) for e in inc.event_ids)
            iid = next((k for k in known if k and k not in taken), None)
            if iid is None:
                iid = inc.incident_id
                while iid in self._used or iid in taken:
                    iid = f"INC-{self._next:04d}"
                    self._next += 1
            inc.incident_id = iid
            taken.add(iid)
        self._used |= taken
        for inc in incidents:
            for e in inc.event_ids:
                self._by_event[e] = inc.incident_id
