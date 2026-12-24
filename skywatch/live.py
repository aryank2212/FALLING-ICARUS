"""Live fusion engine: a fixed amount of work per event, and nothing lost on a restart.

Batch fusion (pipeline.run_fusion) looks at a whole session. Live mode cannot afford that: rebuilding every
chain and incident after each event cost 0.3 s at 1 h of history and grew with every hour. Here each event is
handled twice, and nothing else is recomputed:

1. **On arrival** it is written to SQLite, then scored for a *provisional* decision the map can show at once.
2. **After the settle window** (``SKYWATCH_SETTLE_S``, 195 s: an event competes with those heard up to 60 s after
   it, the gateway accepts them up to 120 s late, plus 15 s for ADS-B to catch up) it is scored again with
   the complete tracks and decided for good. Events are finalised in time order, so the outcome does not
   depend on arrival order and equals batch fusion.

Only final decisions extend a chain, or open or join an incident. Incidents get a permanent ID
(``INC-20261223-0007``) when they open and never merge or renumber.

**No ADS-B, no "unknown".** "Unidentified" means no aircraft that we could see explains the sound. While the feed
is down we cannot see any, so an event that would be ``unknown`` is ``unscored`` instead: listed, counted, and
never an incident or an alert. Matches against tracks received before the gap still stand.

Final decisions, incidents, chains and parameters live in storage.py; recent ones (``SKYWATCH_LIVE_HOURS``, 24)
are kept in memory. An event without a final decision is simply decided after the restart. All methods expect
the dashboard's lock to be held, except ``tick``, ``on_poll`` and ``preview``, which take it themselves.
"""

from __future__ import annotations

import bisect
import dataclasses
import math
import os
import sqlite3
import statistics
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .fusion.anomaly import Incident, build_incidents, make_incident, same_source
from .fusion.association import CONTEXT_S, associate
from .fusion.calibration import NodeCalibration, estimate_offsets
from .fusion.chaining import Chain, build_chains
from .fusion.gnss import check_track, interference_map
from .fusion.matcher import Candidate, FusionParams, MatchResult, decide, score_event
from .ingest.live_adsb import LiveTracks
from .ingest.replay import Session
from .models import AcousticEvent, Station, Track
from .pipeline import FusionOutput, _match_all, redecide
from .storage import Store

SETTLE_S = CONTEXT_S + 120.0 + 15.0
INCIDENT_WINDOW_S = 240.0        # anomaly.build_incidents: no event joins an incident later than this
CHAIN_GAP_S = 1800.0             # the same aircraft heard again after this long is a new pass, so a new chain
PASS_MARGIN_S = 900.0            # track kept either side of a chain when predicting which other nodes should hear it
TRACK_MEMORY_S = 7200.0
COVER_WINDOW_S = 60.0            # sound heard now left the aircraft up to about this long ago (20 km)
MAX_POLL_GAP_S = 60.0            # longer without a successful poll is a hole in coverage
DEGRADED_FRACTION = 0.3          # fewer aircraft than this share of the usual count: the feed is not trusted
CALIBRATE_EVERY_S, CALIBRATION_SPAN_S = 900.0, 6 * 3600.0
GNSS_EVERY_S, TRIM_EVERY_S = 60.0, 600.0
MAX_STORED_CANDIDATES = 20
BATCH = 20                       # events finalised per lock hold, so catching up never blocks node traffic for long


def _env(name: str, default: float) -> float:
    try:
        v = float(os.environ.get(name) or default)
    except ValueError:
        return default
    return v if math.isfinite(v) and v >= 0 else default


def result_from_dict(d: dict[str, Any]) -> MatchResult:
    d = {**d, "candidates": [Candidate(**c) for c in d["candidates"]]}
    return MatchResult(**d)


@dataclass
class _Open:
    """An incident that later events may still join."""
    incident: Incident
    group: list[MatchResult]


@dataclass
class _Pass:
    """One aircraft pass, heard by one or more nodes."""
    chain_id: str
    t_first: float
    t_last: float
    results: dict[str, MatchResult]
    chain: Chain | None = None
    settled: bool = False


@dataclass
class LiveEngine:
    world: Any
    out: FusionOutput
    store: Store
    lock: Any
    params: FusionParams
    on_incident: Callable[[Incident], None] = lambda inc: None   # a final incident was opened or changed
    clock_priors: Any = None
    settle_s: float = field(default_factory=lambda: _env("SKYWATCH_SETTLE_S", SETTLE_S))
    memory_s: float = field(default_factory=lambda: _env("SKYWATCH_LIVE_HOURS", 24.0) * 3600.0)
    status_of: dict[str, str] = field(default_factory=dict)      # incident anchor -> analyst status
    notes_of: dict[str, list[str]] = field(default_factory=dict)
    adsb_store: Any = None
    params_version: int | None = None
    revision: int = 0                                            # bumped on every visible change

    def __post_init__(self) -> None:
        self.tracks = LiveTracks(self.world.tracks)
        self.events: dict[str, AcousticEvent] = {}
        self.stations: dict[str, Station] = {s.node_id: s for s in self.out.stations}
        self.index: dict[str, int] = {}                          # event id -> position in out.results
        self.pending: dict[str, AcousticEvent] = {}
        self.decided_with: dict[str, tuple[float, bool]] = {}    # event id -> (clock offset, covered)
        self.carried_notes: dict[str, tuple[str | None, list[str]]] = {}
        self.heard: dict[str, float] = {}                        # node -> time of its latest event
        self.open: list[_Open] = []
        self.passes: dict[str, _Pass] = {}
        self.horizon = 0.0                                       # everything before this is final
        self.require_coverage = False
        self.poll_ok: list[float] = []
        self.last_poll: dict[str, Any] = {}
        self.usual: tuple[float, float | None] = (-1e18, None)
        self._next = {"calibrate": 0.0, "gnss": 0.0, "trim": 0.0}
        self._stop = threading.Event()
        self.last_error: str | None = None

    # ------------------------------------------------------------------ start
    def boot(self, now: float | None = None) -> None:
        """Resume from the database. Events handed in with ``world`` (a recorded session run as live) are stored too."""
        now = time.time() if now is None else now
        given = [e for e in self.world.events if e.node_id in self.stations]
        for e in given:
            self.store.add_event(e, self.stations[e.node_id])
        active = self.store.active_params()
        if active:
            self.params_version, d = active
            self.params = FusionParams.from_dict(d)
            self.out.params = self.params
        newest = self.store.last_event_time()
        t0 = (newest if newest is not None else now) - self.memory_s
        self.world.events[:] = self.store.events(t0)
        self.events = {e.event_id: e for e in self.world.events}
        for e in self.world.events:
            self.heard[e.node_id] = max(self.heard.get(e.node_id, 0.0), e.t_obs)
        for d, off, covered in self.store.decisions(t0):
            r = result_from_dict(d)
            ev = self.events.get(r.event_id)
            if ev is not None:
                cands, r.candidates = r.candidates, r.candidates[:5]
                self._remember(ev, r, cands, off, covered)
                self.horizon = max(self.horizon, ev.t_obs)
        for e in self.store.undecided_events():
            if e.event_id not in self.events:
                self.world.events.append(e)
                self.events[e.event_id] = e
            self.pending[e.event_id] = e
        self._resume_incidents(t0)
        self._resume_chains(t0)
        self.require_coverage = bool(self.store.stats()["adsb_polls"])
        oldest = min([now, *(e.t_obs for e in self.pending.values())])
        self.poll_ok = [t for t, ok, _ in self.store.polls(oldest - TRACK_MEMORY_S) if ok]
        if given:
            while self.tick(now):
                pass

    def _resume_incidents(self, t0: float) -> None:
        names = {f.name for f in dataclasses.fields(Incident)}
        for d in self.store.live_incidents(t0):
            inc = Incident(**{k: v for k, v in d.items() if k in names})
            self._annotate(inc)
            self.out.incidents.append(inc)
            if inc.t_last >= self.horizon - self._join_window():
                group = [self.out.results[self.index[e]] for e in inc.event_ids if e in self.index]
                if group:
                    self.open.append(_Open(inc, group))
        self.out.incidents.sort(key=lambda i: -i.priority)

    def _resume_chains(self, t0: float) -> None:
        for cid, a, b, d in self.store.chains(t0):
            ch = Chain(**d)
            self.out.chains.append(ch)
            if b >= self.horizon - CHAIN_GAP_S:
                rs = {e: self.out.results[self.index[e]] for e in ch.event_ids if e in self.index}
                self.passes[ch.icao24] = _Pass(cid, a, b, rs, ch)

    def attach_adsb(self, store: Any, now: float | None = None) -> None:
        """Load recent tracks (back to the oldest undecided event) and start requiring ADS-B coverage."""
        now = time.time() if now is None else now
        with self.lock:
            self.adsb_store = store
            self.require_coverage = True
            self.tracks.add(store.rows(self._track_floor(now), now + 60))

    def _track_floor(self, now: float) -> float:
        return min([now - TRACK_MEMORY_S, *(e.t_obs - PASS_MARGIN_S for e in self.pending.values())])

    # ------------------------------------------------------------------ ADS-B coverage
    def on_poll(self, t: float, provider: str, rows: list[dict[str, Any]] | None, error: str | None) -> None:
        """Record one poll. ``rows`` is None when it failed."""
        ok, n = rows is not None, len(rows) if rows is not None else -1
        with self.lock:
            if rows is not None:
                self.tracks.add(rows)
                usual = self._usual_count(t)
                if usual is not None and n < DEGRADED_FRACTION * usual:
                    ok, error = False, f"degraded: {n} aircraft, usually about {usual:.0f} at this hour"
                self.revision += 1
            if ok:
                bisect.insort(self.poll_ok, t)   # sorted even if the system clock steps back
            if ok != self.last_poll.get("ok"):
                self.revision += 1
            self.last_poll = {"t": t, "provider": provider, "ok": ok, "aircraft": max(n, 0), "error": error}
        self.store.add_poll(t, provider, ok, n, error)

    def _usual_count(self, now: float) -> float | None:
        """Median aircraft count at this time of day over the past week, or None without 3 days to compare with."""
        if now - self.usual[0] < 600:
            return self.usual[1]
        counts: list[int] = []
        days = 0
        for d in range(1, 8):
            c = [n for _, _, n in self.store.polls(now - d * 86_400 - 1800, now - d * 86_400 + 1800) if n >= 0]
            days += bool(c)
            counts += c
        med = statistics.median(counts) if days >= 3 else None
        self.usual = (now, med if med is not None and med >= 5 else None)
        return self.usual[1]

    def covered(self, t: float) -> bool:
        """Was ADS-B being received while the sound heard at ``t`` was emitted and travelling?"""
        if not self.require_coverage:
            return True
        ok = self.poll_ok
        i = bisect.bisect_right(ok, t - COVER_WINDOW_S)
        if i == 0:
            return False
        prev = ok[i - 1]
        for p in ok[i:]:
            if p - prev > MAX_POLL_GAP_S:
                return False
            prev = p
            if p >= t:
                return True
        return t - prev <= MAX_POLL_GAP_S

    # ------------------------------------------------------------------ one event
    def ingest(self, ev: AcousticEvent, st: Station, digest: str | None = None) -> MatchResult:
        """Store an accepted event (this must succeed before the node is told so), then decide provisionally."""
        self.store.add_event(ev, st, digest)
        if ev.node_id not in self.stations:
            st = dataclasses.replace(st)
            self.stations[ev.node_id] = st
            self.out.stations.append(st)
        self.world.events.append(ev)
        self.events[ev.event_id] = ev
        self.heard[ev.node_id] = max(self.heard.get(ev.node_id, 0.0), ev.t_obs)
        self.pending[ev.event_id] = ev
        return self._decide(ev)

    def _neighbours(self, ev: AcousticEvent, window_s: float) -> list[AcousticEvent]:
        """Other events within ``window_s`` of ``ev``. Events are kept in arrival order, up to 120 s off time order."""
        out = []
        for e in reversed(self.world.events):
            if e.t_obs < ev.t_obs - window_s - 300.0:
                break
            if e.event_id != ev.event_id and abs(e.t_obs - ev.t_obs) <= window_s:
                out.append(e)
        return out

    def _context(self, ev: AcousticEvent, st: Station, final: bool) -> dict[str, tuple[AcousticEvent, list[Candidate]]]:
        """The events ``ev`` competes with, and their candidates. For a final decision these are scored afresh,
        because the stored ones may date from arrival (positions still missing), from a database that keeps only
        the best few, or from before a clock correction. Nothing about those events is decided or stored here."""
        out = {}
        for e in self._neighbours(ev, CONTEXT_S):
            if e.node_id != ev.node_id:
                continue
            if not final:
                if e.event_id in self.out.scored:
                    out[e.event_id] = self.out.scored[e.event_id]
                continue
            try:
                out[e.event_id] = (e, score_event(e, st, self.world.tracks, self.params))
            except Exception as x:  # noqa: BLE001 - a neighbour that cannot be scored must not spoil this event
                self.last_error = f"scoring {e.event_id}: {type(x).__name__}: {x}"[:300]
        return out

    def _decide(self, ev: AcousticEvent, final: bool = False) -> MatchResult:
        st, p = self.stations[ev.node_id], self.params
        t = time.perf_counter()
        covered = self.covered(ev.t_obs)
        try:
            cands = score_event(ev, st, self.world.tracks, p)
            if p.joint_association:
                near = {ev.event_id: (ev, cands), **self._context(ev, st, final)}
                r = associate(near, p, only=[ev.event_id])[0]
            elif p.one_to_one or p.joint_weight:   # these look at neighbouring events as well
                near = {ev.event_id: (ev, cands), **{e.event_id: self.out.scored[e.event_id] for e in self._neighbours(ev, 300.0)
                                                        if e.event_id in self.out.scored}}
                r = next(x for x in redecide(near, p) if x.event_id == ev.event_id)
            else:
                r = decide(ev, cands, p)
        except Exception as e:  # noqa: BLE001 - one odd event must not stop every later one from being decided
            self.last_error = f"scoring {ev.event_id}: {type(e).__name__}: {e}"[:300]
            cands, covered = [], False
            r = decide(ev, [], p)
        if r.status == "unknown" and not covered:
            r.status = "unscored"
            r.notes = ["no usable ADS-B data around this time, so it cannot be called unidentified; not raised as an incident"]
        self._remember(ev, r, cands, st.clock_offset_s, covered)
        lat = self.out.latency_ms
        ms = (time.perf_counter() - t) * 1000
        lat["per_event_mean"] = round(ms if not lat.get("per_event_mean") else 0.95 * lat["per_event_mean"] + 0.05 * ms, 3)
        self.revision += 1
        return r

    def _remember(self, ev: AcousticEvent, r: MatchResult, cands: list[Candidate], offset: float, covered: bool) -> None:
        i = self.index.get(ev.event_id)
        if i is None:
            self.index[ev.event_id] = len(self.out.results)
            self.out.results.append(r)
        else:
            self.out.results[i] = r
        self.out.scored[ev.event_id] = (ev, cands)
        self.decided_with[ev.event_id] = (offset, covered)

    def add_note(self, r: MatchResult, note: str) -> None:
        """Attach a note that must survive the final decision, as long as that picks the same aircraft."""
        r.notes.append(note)
        self.carried_notes.setdefault(r.event_id, (r.icao24, []))[1].append(note)

    def is_final(self, event_id: str) -> bool:
        return event_id in self.index and event_id not in self.pending

    # ------------------------------------------------------------------ the settle window has passed
    def tick(self, now: float | None = None) -> bool:
        """Finalise what is due and do periodic work. True if more events are already waiting."""
        now = time.time() if now is None else now
        with self.lock:
            due = sorted((e for e in self.pending.values() if e.t_obs + self.settle_s <= now),
                         key=lambda e: (e.t_obs, e.event_id))
            for ev in due[:BATCH]:
                self._finalise(ev)
                self._periodic(ev.t_obs)
            if len(due) > BATCH:
                return True
            self.horizon = max(self.horizon, min([now - self.settle_s, *(e.t_obs for e in self.pending.values())]))
            self._settle_chains()
            self._periodic(self.horizon)
            if now >= self._next["trim"]:
                self._next["trim"] = now + TRIM_EVERY_S
                self._trim(now)
            gnss_due = now >= self._next["gnss"]
            if gnss_due:
                self._next["gnss"] = now + GNSS_EVERY_S
                tracks = [dataclasses.replace(t, points=list(t.points)) for t in self.world.tracks]
        if gnss_due:  # outside the lock: this walks every position in memory
            gnss, cells = [check_track(t) for t in tracks], interference_map(tracks)
            with self.lock:
                self.out.gnss, self.out.interference = gnss, cells
        return False

    def _finalise(self, ev: AcousticEvent) -> None:
        r = self._decide(ev, final=True)
        icao, notes = self.carried_notes.get(ev.event_id, (None, []))
        if notes and icao == r.icao24:
            r.notes += [n for n in notes if n not in r.notes]
        offset, covered = self.decided_with[ev.event_id]
        self.horizon = max(self.horizon, ev.t_obs)
        d = r.to_dict()
        # keep more candidates than the UI shows, so a replay after a restart still has them
        best = max((c.log_likelihood for c in self.out.scored[ev.event_id][1]), default=0.0)
        kept = {c.icao24 for c in r.candidates}
        d["candidates"] += [dataclasses.asdict(c) for c in sorted(self.out.scored[ev.event_id][1], key=lambda c: -c.log_likelihood)
                            if c.icao24 not in kept and c.log_likelihood > best - 15][:MAX_STORED_CANDIDATES - len(kept)]
        with self.store.tx():  # all of it or none: after an error or a crash the event is simply decided again
            self.store.put_decision(ev.event_id, ev.t_obs, r.status, self.params_version, offset, covered, d)
            changed = self._to_incident(ev, r) if r.status == "unknown" else None
            if r.status == "matched":
                self._to_chain(ev, r)
        del self.pending[ev.event_id]
        self.carried_notes.pop(ev.event_id, None)
        if changed is not None:
            self.on_incident(changed)

    def _join_window(self) -> float:
        # events are compared on corrected clocks but finalised on raw time
        return INCIDENT_WINDOW_S + 2 * max((abs(s.clock_offset_s) for s in self.stations.values()), default=0.0)

    def _to_incident(self, ev: AcousticEvent, r: MatchResult) -> Incident:
        window = self._join_window()
        self.open = [o for o in self.open if o.incident.t_last + window >= ev.t_obs]
        o = next((o for o in self.open if ev.event_id in o.incident.event_ids), None)
        if o is None:
            o = next((o for o in self.open if same_source(r, o.group[-1], self.events, self.stations)), None)
        if o is None:
            inc = make_incident(self.store.next_incident_id(ev.t_obs), [r], self.events, self.stations)
            group = [r]
        else:
            group = [x for x in o.group if x.event_id != r.event_id] + [r]
            inc = make_incident(o.incident.incident_id, group, self.events, self.stations)
        self._annotate(inc)
        self.store.upsert_incidents([inc], live=True)
        if o is None:
            self.open.append(_Open(inc, group))
            self.out.incidents.append(inc)
        else:  # update in place: others hold a reference to this incident
            o.group = group
            for f in dataclasses.fields(Incident):
                setattr(o.incident, f.name, getattr(inc, f.name))
            inc = o.incident
        self.out.incidents.sort(key=lambda i: -i.priority)
        return inc

    def closed_incidents(self) -> list[Incident]:
        """Incidents no further event can join: the evidence is complete."""
        w = self._join_window()
        return [i for i in self.out.incidents if i.t_last + w < self.horizon]

    def _annotate(self, inc: Incident) -> None:
        inc.status = self.status_of.get(inc.event_ids[0], "open")
        inc.analyst_notes = list(self.notes_of.get(inc.event_ids[0], []))

    def analyst_changed(self) -> None:
        """The analyst's verdicts or notes changed: update and store the incidents they touch."""
        changed = []
        for inc in self.out.incidents:
            before = (inc.status, inc.analyst_notes)
            self._annotate(inc)
            if before != (inc.status, inc.analyst_notes):
                changed.append(inc)
        self.store.upsert_incidents(changed, live=True)
        self.revision += 1

    # ------------------------------------------------------------------ chains
    def _to_chain(self, ev: AcousticEvent, r: MatchResult) -> None:
        assert r.icao24 is not None
        ps = self.passes.get(r.icao24)
        if ps is None or ev.t_obs - ps.t_last > CHAIN_GAP_S:
            ps = _Pass(f"{r.icao24}@{ev.event_id}", ev.t_obs, ev.t_obs, {})
            self.passes[r.icao24] = ps
        ps.results[ev.event_id] = r
        ps.t_last, ps.settled = max(ps.t_last, ev.t_obs), False
        self._rebuild_chain(r.icao24, ps, ev.t_obs)

    def _rebuild_chain(self, icao: str, ps: _Pass, until: float) -> None:
        a, b = ps.t_first - PASS_MARGIN_S, ps.t_last + PASS_MARGIN_S
        pts = [p for t in self.world.tracks if t.icao24 == icao for p in t.points if a <= p.t <= b]
        meta = next((t for t in reversed(self.world.tracks) if t.icao24 == icao), None)
        tr = {icao: Track(icao, meta.callsign, meta.category, sorted(pts, key=lambda p: p.t))} if meta and pts else {}
        # a node that has sent nothing for hours (or ever: "home" has no microphone) did not "miss" the aircraft
        nodes = [s for s in self.out.stations if self.heard.get(s.node_id, -1e18) >= a - CALIBRATION_SPAN_S]
        before = {e: list(r.notes) for e, r in ps.results.items()}
        ch = build_chains(list(ps.results.values()), tr, nodes, self.params, (a, until))[0]
        if ch == ps.chain:
            return
        if ps.chain in self.out.chains:
            self.out.chains.remove(ps.chain)
        ps.chain = ch
        self.out.chains.append(ch)
        self.out.chains.sort(key=lambda c: -len(c.stations))
        with self.store.tx():
            self.store.put_chain(ps.chain_id, icao, ps.t_first, ps.t_last, ch.to_dict())
            for e, r in ps.results.items():
                if r.notes != before[e]:
                    self.store.update_decision_notes(e, r.notes)

    def _settle_chains(self) -> None:
        """Once every node has had time to hear a pass, check one last time which of them did not."""
        for icao, ps in list(self.passes.items()):
            if not ps.settled and self.horizon > ps.t_last + PASS_MARGIN_S:
                ps.settled = True
                if ps.results:
                    self._rebuild_chain(icao, ps, self.horizon)
            if self.horizon > ps.t_last + CHAIN_GAP_S:
                del self.passes[icao]

    # ------------------------------------------------------------------ periodic work
    def _periodic(self, t: float) -> None:
        if t >= self._next["calibrate"]:
            self._next["calibrate"] = t + CALIBRATE_EVERY_S
            self._calibrate(t)

    def _calibrate(self, t: float) -> None:
        """Estimate node clocks from recent final matches. A correction applies to later events only, and each
        match counts once towards the persistent belief (clock_prior.py), across restarts too."""
        by_node: dict[str, list[MatchResult]] = {}
        since = {n: float(self.store.meta(f"clock_used:{n}") or 0.0) for n in self.stations}
        first: dict[str, float] = {}
        for r in self.out.results:
            ev, st = self.events[r.event_id], self.stations[r.node_id]
            if (r.status == "matched" and r.event_id not in self.pending and ev.t_obs > max(since[r.node_id], t - CALIBRATION_SPAN_S)
                    and abs(self.decided_with[r.event_id][0] - st.clock_offset_s) < 1e-6):
                by_node.setdefault(r.node_id, []).append(r)
                first[r.node_id] = min(first.get(r.node_id, ev.t_obs), ev.t_obs)
        for node, rs in by_node.items():
            est = estimate_offsets(rs).get(node)
            if est is None and t - first[node] >= CALIBRATION_SPAN_S - CALIBRATE_EVERY_S:
                # six quiet hours: still evidence for the belief, though not a correction in its own right
                est = estimate_offsets(rs, min_passes=2, significance=0.0).get(node)
            if est is None:
                continue
            st = self.stations[node]
            total = NodeCalibration(node, est.n_passes, round(st.clock_offset_s + est.clock_offset_s, 3), est.std_error_s,
                                    est.residual_spread_s)
            offset = total.clock_offset_s
            if self.clock_priors is not None:
                self.clock_priors.observe({node: total}, now=t)
                self.clock_priors.save()
                offset = self.clock_priors.initial_offsets(now=t).get(node, offset)
            st.clock_offset_s = offset
            self.out.calibration[node] = dataclasses.replace(total, clock_offset_s=offset)
            self.store.set_meta(f"clock_used:{node}", repr(t))
            self.revision += 1

    def _trim(self, now: float) -> None:
        if self.adsb_store is not None:   # a recorded session keeps the tracks it came with
            self.tracks.trim(self._track_floor(now))
        k = bisect.bisect_left(self.poll_ok, self._track_floor(now))
        del self.poll_ok[:k]
        self.store.prune_polls(now - 30 * 86_400)
        if not self.events:
            return
        cut = max(e.t_obs for e in self.events.values()) - self.memory_s
        old = {i for i, e in self.events.items() if e.t_obs < cut and i not in self.pending}
        if not old:
            return
        # new lists, not in-place edits, so a snapshot being investigated stays whole
        self.out.results = [r for r in self.out.results if r.event_id not in old]
        self.index = {r.event_id: i for i, r in enumerate(self.out.results)}
        self.world.events = [e for e in self.world.events if e.event_id not in old]
        for i in old:
            del self.events[i]
            self.out.scored.pop(i, None)
            self.decided_with.pop(i, None)
        self.out.incidents = [i for i in self.out.incidents if i.t_last >= cut]
        self.out.chains = [c for c in self.out.chains if any(e in self.events for e in c.event_ids)]

    # ------------------------------------------------------------------ parameters
    def set_params(self, p: FusionParams) -> int:
        """Use ``p`` for everything finalised from now on. Decisions already made keep the version they were made with."""
        self.params_version = self.store.add_params(p.to_dict())
        self.params = self.out.params = p
        self.revision += 1
        return self.params_version

    def preview(self, p: FusionParams, decision_only: bool) -> dict[str, Any]:
        """What ``p`` would have decided for the events in memory. Changes nothing."""
        with self.lock:
            scored = dict(self.out.scored)
            now_r = list(self.out.results)
            covered = {e: c for e, (_, c) in self.decided_with.items()}
            events = dict(self.events)
            stations = {n: dataclasses.replace(s) for n, s in self.stations.items()}
            tracks = [dataclasses.replace(t, points=list(t.points)) for t in self.world.tracks]
        if decision_only:
            new = redecide(scored, p)
        else:  # geometry needs the tracks, and only those of the last hours are in memory
            since = max((e.t_obs for e in events.values()), default=0.0) - TRACK_MEMORY_S
            new = _match_all([e for e in events.values() if e.t_obs >= since], stations, tracks, p)[0]
        for r in new:
            if r.status == "unknown" and not covered.get(r.event_id, True):
                r.status = "unscored"
        ids = {r.event_id for r in new}
        cur = [r for r in now_r if r.event_id in ids]

        def summary(rs: list[MatchResult]) -> dict[str, int]:
            c = {s: sum(r.status == s for r in rs) for s in ("matched", "unknown", "noise", "unscored")}
            return {**c, "incidents": len(build_incidents(rs, events, stations))}
        return {"counts": summary(new), "current": summary(cur), "events": len(new)}

    # ------------------------------------------------------------------ snapshots for investigations
    def snapshot(self, incident: Incident) -> tuple[FusionOutput, Any]:
        """A frozen (fusion output, world) an investigation can read for minutes while live data keeps arriving."""
        if all(e in self.events for e in incident.event_ids):
            out = dataclasses.replace(self.out, results=list(self.out.results), chains=list(self.out.chains),
                                      incidents=list(self.out.incidents), stations=[dataclasses.replace(s) for s in self.out.stations],
                                      calibration=dict(self.out.calibration), scored={})
            events, tracks = list(self.world.events), self.world.tracks
        else:  # older than what is kept in memory: read that period back from the database
            a, b = incident.t_first - 1800, incident.t_last + 1800
            events = self.store.events(a, b)
            out = dataclasses.replace(self.out, results=[result_from_dict(d) for d, _, _ in self.store.decisions(a, b)],
                                      chains=[Chain(**d) for _, _, _, d in self.store.chains(a, b)], incidents=[incident], scored={})
            tracks = self.adsb_store.tracks(a, b) if self.adsb_store is not None else []
        world = Session(list(self.world.stations), [dataclasses.replace(t, points=list(t.points)) for t in tracks], events,
                        dict(getattr(self.world, "context", None) or {}), "live")
        return out, world

    def find_incident(self, incident_id: str) -> Incident | None:
        inc = next((i for i in self.out.incidents if i.incident_id == incident_id), None)
        if inc is None:
            names = {f.name for f in dataclasses.fields(Incident)}
            d = next(iter(self.store.live_incidents(incident_id=incident_id)), None)
            inc = Incident(**{k: v for k, v in d.items() if k in names}) if d else None
            if inc is not None:
                self._annotate(inc)
        return inc

    # ------------------------------------------------------------------ status and thread
    def status(self, now: float | None = None) -> dict[str, Any]:
        now = time.time() if now is None else now
        oldest = min((e.t_obs for e in self.pending.values()), default=None)
        return {
            "live": True, "revision": self.revision, "settle_s": self.settle_s, "events": len(self.events),
            "provisional": len(self.pending),
            "lag_s": round(max(0.0, now - oldest - self.settle_s), 1) if oldest is not None else 0.0,
            "unscored": sum(r.status == "unscored" for r in self.out.results),
            "params_version": self.params_version,
            "adsb": {"polling": self.adsb_store is not None, "covered": self.covered(now), "tracks": len(self.world.tracks),
                     "last_success_age_s": round(now - self.poll_ok[-1], 1) if self.poll_ok else None, **self.last_poll},
            "last_error": self.last_error}

    def run(self, after_tick: Callable[[], None] = lambda: None) -> None:
        while not self._stop.is_set():
            more = False
            try:
                more = self.tick()
                if not more:
                    after_tick()
            except sqlite3.Error as e:  # e.g. disk full: nothing was marked final, so it is retried
                self.last_error = f"{type(e).__name__}: {e}"
                print(f"[live] {self.last_error}")
                self._stop.wait(10)
            except Exception as e:  # noqa: BLE001 - keep deciding
                self.last_error = f"{type(e).__name__}: {e}"
                print(f"[live] {self.last_error}")
            if not more:
                self._stop.wait(1.0)

    def start(self, after_tick: Callable[[], None] = lambda: None) -> None:
        threading.Thread(target=self.run, args=(after_tick,), daemon=True, name="skywatch-live").start()

    def stop(self) -> None:
        self._stop.set()
