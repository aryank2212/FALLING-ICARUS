"""Is a sensor node still working? Judged from what it should have heard, not only from how long it has been quiet.

Nodes send events and nothing else, so a dead microphone and a quiet sky look the same: silence. What tells them
apart is ADS-B. Every aircraft that passes close enough to be clearly audible is a test the node either passes
(some event at about the predicted time) or misses. A node that usually hears such passes and has now missed
several in a row is probably down.

Statuses
  ok       heard something since the last few aircraft it should have heard
  quiet    nothing for a while, but too few aircraft passed close by to tell why
  silent   missed so many expected passes in a row that chance is an unlikely explanation
  never    no event at all from this node
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from typing import Any

from .fusion.matcher import FusionParams, audibility
from .fusion.sound_delay import closest_approach
from .models import AcousticEvent, Station, Track

P_AUDIBLE = 0.8          # only passes the node should clearly hear count as a test
MATCH_S = 45.0           # an event this close to the predicted time counts as "heard it"
GRACE_S = 60.0           # an event may still be on its way
QUIET_S = 1800.0
MIN_MISSED = 3
MAX_CHANCE = 0.02        # missing that many passes in a row by chance: below this the node is called silent


@dataclass
class NodeHealth:
    node_id: str
    status: str
    last_event_t: float | None
    events: int
    by_status: dict[str, int]
    expected: int            # clearly audible passes in the period we have tracks for
    heard: int               # of those, how many came with an event
    missed_since: int        # passes missed since the node's last event
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _ago(s: float) -> str:
    return f"{s / 60:.0f} min" if s < 5400 else f"{s / 3600:.1f} h" if s < 172_800 else f"{s / 86_400:.0f} days"


def _passes(tr: Track, stations: list[Station], p: FusionParams) -> list[tuple[str, float]]:
    """(node, time heard) for each station that should clearly hear this track. The same test as
    ``chaining.predict_arrivals``, but searching only around the nearest position report: with hundreds of aircraft
    the full search takes seconds."""
    if not tr.points or not stations:
        return []
    kx = 111_320.0 * math.cos(math.radians(stations[0].lat))
    reach = (max(p.audible_r50_m.values()) + 5_000.0) ** 2   # margin for the gap between two reports
    out = []
    for s in stations:
        d2, k = min((((q.lat - s.lat) * 111_320.0) ** 2 + ((q.lon - s.lon) * kx) ** 2, k) for k, q in enumerate(tr.points))
        if d2 >= reach:
            continue
        a, b = tr.points[max(k - 1, 0)].t, tr.points[min(k + 1, len(tr.points) - 1)].t
        cpa = closest_approach(tr, s, p.c, a - 1, b + 1)
        # a track that starts or ends at its closest point is only partly seen: the aircraft may never have come close
        if cpa and audibility(cpa.range_m, tr.expected_class, p) >= P_AUDIBLE and tr.t_start + 5 < cpa.t_cpa < tr.t_end - 5:
            out.append((s.node_id, cpa.t_heard))
    return out


def node_health(stations: Iterable[Station], tracks: Iterable[Track], events: Iterable[AcousticEvent],
                status_of: dict[str, str], p: FusionParams, now: float, t_from: float | None = None) -> list[NodeHealth]:
    """``status_of``: event id -> decision. ``t_from``: when observation began; passes before it are not held
    against a node."""
    stations = list(stations)
    times: dict[str, list[float]] = {s.node_id: [] for s in stations}
    kinds: dict[str, Counter[str]] = {s.node_id: Counter() for s in stations}
    for e in events:
        if e.node_id in times:
            times[e.node_id].append(e.t_obs)
            kinds[e.node_id][status_of.get(e.event_id, "undecided")] += 1
    due: dict[str, list[float]] = {s.node_id: [] for s in stations}
    for tr in tracks:
        for node, t_heard in _passes(tr, stations, p):
            if t_heard <= now - GRACE_S:
                due[node].append(t_heard)
    out = []
    for s in stations:
        ts = sorted(times[s.node_id])
        last = ts[-1] if ts else None
        start = max(t_from if t_from is not None else float("-inf"), ts[0] if ts else float("-inf")) - MATCH_S
        tests = [t for t in due[s.node_id] if t >= start]
        off = s.clock_offset_s
        heard = sum(any(abs(x - off - t) <= MATCH_S for x in ts) for t in tests)
        missed = sum(last is not None and t > last - off + MATCH_S for t in tests)
        before = len(tests) - missed
        # how often this node hears such a pass, from its own record; starts from a cautious 60%
        rate = (heard + 0.6 * 4) / (before + 4)
        chance = (1 - min(rate, 0.95)) ** missed
        if last is None:
            status, reason = "never", "No event from this node yet. If it has a microphone, check that it is running and has the right key."
        elif missed >= MIN_MISSED and chance <= MAX_CHANCE:
            status = "silent"
            reason = (f"Nothing for {_ago(now - last)}, while {missed} aircraft passed close enough to be heard. "
                      + (f"Before that it heard {heard} of {before} such passes. " if before else "")
                      + "Check its power, network and microphone.")
        elif now - last > QUIET_S:
            status = "quiet"
            reason = (f"Nothing for {_ago(now - last)}. " + (f"Only {missed} aircraft passed close enough to be heard since then"
                      if missed else "No tracked aircraft passed close enough to be heard since then") + ", so this may just be a quiet sky.")
        else:
            status, reason = "ok", f"Last event {_ago(max(0.0, now - last))} ago." if now - last >= 60 else "Heard something in the last minute."
        out.append(NodeHealth(s.node_id, status, last, len(ts), dict(kinds[s.node_id]), len(tests), heard, missed, reason))
    order = {"silent": 0, "quiet": 1, "never": 2, "ok": 3}
    return sorted(out, key=lambda h: (order[h.status], h.node_id))
