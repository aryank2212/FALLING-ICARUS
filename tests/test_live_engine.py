import random
import sqlite3

import pytest

from skywatch.eval.live_bench import adsb_rows, new_engine, replay
from skywatch.fusion.anomaly import IncidentIds, build_incidents
from skywatch.fusion.matcher import score_event
from skywatch.ingest.adsb import AdsbStore
from skywatch.ingest.live_adsb import AdsbIngester, LiveTracks
from skywatch.models import AcousticEvent, Station
from skywatch.pipeline import run_fusion
from skywatch.sim.synthetic import generate
from skywatch.storage import Store

NEVER = float("inf")


def _engine(sc, path, **kw):
    e = new_engine(sc.stations, path, **kw)
    e.boot(now=sc.t0 - 1000)
    e._next["calibrate"] = NEVER            # compared with a batch run that does not calibrate either
    return e


def _decisions(e):
    return {r.event_id: (r.status, r.icao24, r.p_unknown, r.confidence) for r in e.out.results}


def _groups(incidents):
    return sorted((i.event_ids, i.priority, i.corroborated) for i in incidents)


def _in_order(e):
    return sorted(e.out.incidents, key=lambda i: i.incident_id)


def _chains(chains):
    return sorted((c.icao24, c.stations, c.combined_confidence, sorted(c.missed_predictions)) for c in chains)


@pytest.fixture(scope="module")
def sc():
    return generate(seed=102, duration_s=2400, n_adsb=30)


@pytest.fixture(scope="module")
def full_run(sc, tmp_path_factory):
    e = _engine(sc, tmp_path_factory.mktemp("full") / "c.sqlite")
    replay(e, sc)
    return e


def test_same_answers_as_batch_fusion(sc, full_run):
    out = run_fusion(sc.stations, sc.tracks, sc.events, calibrate=False)
    assert _decisions(full_run) == {r.event_id: (r.status, r.icao24, r.p_unknown, r.confidence) for r in out.results}
    assert _groups(full_run.out.incidents) == _groups(out.incidents) and out.incidents
    assert [c[:3] for c in _chains(full_run.out.chains)] == [c[:3] for c in _chains(out.chains)]
    assert not full_run.pending


def test_arrival_order_does_not_matter(sc, full_run, tmp_path):
    e = _engine(sc, tmp_path / "c.sqlite")
    rng = random.Random(1)
    late = {ev.event_id: rng.uniform(0, 115) for ev in sc.events}     # the gateway accepts up to 120 s late
    st = {s.node_id: s for s in sc.stations}
    rows = adsb_rows(sc)
    todo = sorted(sc.events, key=lambda ev: ev.t_obs + late[ev.event_id])
    k = 0
    now = rows[0]["t"]
    while now < max(rows[-1]["t"], sc.events[-1].t_obs) + 400:
        batch = []
        while k < len(rows) and rows[k]["t"] <= now:
            batch.append(rows[k])
            k += 1
        e.on_poll(now, "sim", batch, None)
        while todo and todo[0].t_obs + late[todo[0].event_id] <= now:
            ev = todo.pop(0)
            e.ingest(ev, st[ev.node_id])
        while e.tick(now):
            pass
        now += 10
    assert _decisions(e) == _decisions(full_run)
    assert [(i.incident_id, i.event_ids) for i in _in_order(e)] == [(i.incident_id, i.event_ids) for i in _in_order(full_run)]


def test_crash_and_restart_loses_and_changes_nothing(sc, full_run, tmp_path):
    import dataclasses
    cut = sc.t0 + 1300.0
    path = tmp_path / "c.sqlite"
    a = _engine(sc, path)
    st = {s.node_id: s for s in sc.stations}
    rows = adsb_rows(sc)
    for r0 in range(0, len(rows), 200):
        a.on_poll(rows[r0]["t"], "sim", rows[r0:r0 + 200], None)
    first = [ev for ev in sc.events if ev.t_obs <= cut]
    for ev in first:
        a.ingest(ev, st[ev.node_id])
    while a.tick(cut):
        pass
    assert a.pending and a.out.incidents                                  # stopped with undecided events
    ids = {i.event_ids[0]: i.incident_id for i in a.out.incidents}
    a.store.close()                                                       # no goodbye: nothing is flushed on exit

    b = new_engine(sc.stations, path)
    b.boot(now=cut)
    b._next["calibrate"] = NEVER
    assert set(b.pending) == set(a.pending)
    assert {i.event_ids[0]: i.incident_id for i in b.out.incidents} == ids
    assert b.require_coverage                                             # the poll log survived as well
    b.tracks.add(rows)
    b.poll_ok = [sc.t0 - 600 + k * 30.0 for k in range(200)]              # as if polled steadily, before and after
    for ev in sc.events:
        if ev.t_obs > cut:
            b.ingest(dataclasses.replace(ev), st[ev.node_id])
    while b.tick(sc.t0 + 10_000):
        pass
    assert _decisions(b) == _decisions(full_run)
    assert [(i.incident_id, i.event_ids) for i in _in_order(b)] == [(i.incident_id, i.event_ids) for i in _in_order(full_run)]
    assert [c[:3] for c in _chains(b.out.chains)] == [c[:3] for c in _chains(full_run.out.chains)]


def test_context_is_scored_afresh_for_a_final_decision(sc, full_run, tmp_path):
    """What is stored about the events around the one being decided may be cut short (database), from before a
    clock correction, or from arrival. None of that may reach a final decision, and none of it may be changed."""
    e = _engine(sc, tmp_path / "c.sqlite")
    replay(e, sc)
    kept = dict(e.out.scored)
    busy = [ev for ev in sc.events if any(n.node_id == ev.node_id for n in e._neighbours(ev, 60.0))]
    assert len(busy) > 10
    node = e.stations[busy[0].node_id]
    node.clock_offset_s += 2.0                       # as after a calibration
    for ev in busy:
        st = e.stations[ev.node_id]
        near = e._context(ev, st, final=True)
        assert near and all(cands == score_event(n, st, e.world.tracks, e.params) for n, cands in near.values())
    assert e.out.scored == kept and not e.pending
    node.clock_offset_s -= 2.0
    e.out.scored = {k: (ev, []) for k, (ev, _) in kept.items()}      # nothing usable is left of the stored ones
    for ev in busy:
        r = e._decide(ev, final=True)
        assert (r.status, r.icao24, r.p_unknown, r.confidence) == _decisions(full_run)[ev.event_id]


def test_a_neighbour_that_cannot_be_scored_does_not_spoil_a_good_event(sc, tmp_path, monkeypatch):
    import skywatch.live as live
    e = _engine(sc, tmp_path / "c.sqlite")
    replay(e, sc)
    ev, bad = next((a, n[0]) for a in sc.events if e.out.results[e.index[a.event_id]].status == "matched"
                   and (n := [x for x in e._neighbours(a, 60.0) if x.node_id == a.node_id]))

    def broken(x, *a, **k):
        if x.event_id == bad.event_id:
            raise ValueError("odd event")
        return score_event(x, *a, **k)
    monkeypatch.setattr(live, "score_event", broken)
    r = e._decide(ev, final=True)
    assert r.candidates and r.status != "unscored" and bad.event_id in e.last_error


def test_work_per_event_does_not_grow(sc, tmp_path, monkeypatch):
    import skywatch.live as live
    seen = []
    real = live.build_chains
    monkeypatch.setattr(live, "build_chains", lambda rs, *a: seen.append(len(rs)) or real(rs, *a))
    e = _engine(sc, tmp_path / "c.sqlite")
    replay(e, sc)
    assert seen and max(seen) <= 12                                       # one aircraft pass, never the whole history
    assert len(e.out.results) > 80


def test_memory_is_bounded_and_history_stays_readable(sc, tmp_path):
    e = _engine(sc, tmp_path / "c.sqlite", memory_s=600.0)
    replay(e, sc)
    e._trim(sc.t0 + 1e6)
    newest = max(ev.t_obs for ev in sc.events)
    assert all(ev.t_obs >= newest - 600 for ev in e.world.events) and len(e.events) < len(sc.events)
    old = next(d for d in e.store.live_incidents() if d["t_last"] < newest - 700)
    inc = e.find_incident(old["incident_id"])
    assert inc is not None and inc.event_ids == old["event_ids"]
    out, world = e.snapshot(inc)                                          # can still be investigated
    assert all(out.result_for(x) for x in inc.event_ids) and {x.event_id for x in world.events} >= set(inc.event_ids)


# ---------------------------------------------------------------------- coverage

def test_outage_gives_unscored_events_not_incidents(sc, full_run, tmp_path):
    a, b = sc.t0 + 600, sc.t0 + 1500
    raised = []
    e = _engine(sc, tmp_path / "c.sqlite", on_incident=raised.append)
    e.require_coverage = True
    replay(e, sc, outages=[(a, b)])
    ev = {x.event_id: x for x in sc.events}
    inside = [r for r in e.out.results if a + 70 < ev[r.event_id].t_obs < b]
    assert any(r.status == "unscored" for r in inside) and not any(r.status == "unknown" for r in inside)
    assert not any(a + 70 < ev[x].t_obs < b for i in raised for x in i.event_ids)
    base = _decisions(full_run)                                           # far from the outage nothing changes
    far = [r for r in e.out.results if ev[r.event_id].t_obs < a - 200 or ev[r.event_id].t_obs > b + 1000]
    assert far and all(_decisions(e)[r.event_id] == base[r.event_id] for r in far)


def test_coverage_window(tmp_path):
    e = new_engine([Station("n", 52, 5)], tmp_path / "c.sqlite")
    assert e.covered(1000)                                                # no feed configured: nothing to require
    e.require_coverage = True
    assert not e.covered(1000)
    for t in range(900, 1001, 10):
        e.on_poll(float(t), "x", [], None)
    assert e.covered(1000) and e.covered(1040) and not e.covered(1070) and not e.covered(940)
    e.on_poll(1100.0, "x", [], None)
    assert not e.covered(1090)                                            # a 100 s hole before it


def test_far_fewer_aircraft_than_usual_is_not_trusted(tmp_path):
    now = 10 * 86_400.0
    e = new_engine([Station("n", 52, 5)], tmp_path / "c.sqlite")
    for d in range(1, 5):
        for k in range(5):
            e.store.add_poll(now - d * 86_400 + k * 60, "x", True, 40)
    row = {"t": now, "lat": 52.0, "lon": 5.0, "alt_m": 1000.0}
    e.on_poll(now, "x", [{**row, "icao24": f"{i:06x}"} for i in range(30)], None)
    assert e.last_poll["ok"]
    e.on_poll(now + 5, "x", [{**row, "icao24": "aaaaaa"}], None)
    assert not e.last_poll["ok"] and "degraded" in e.last_poll["error"]


class _FakePoller:
    def __init__(self, script):
        self.provider, self.script, self.asked = "adsb.lol", script, []

    def poll(self):
        self.asked.append(self.provider)
        if self.script[self.provider]:
            return [{"icao24": "abc123", "t": 1.0 * len(self.asked), "lat": 52.0, "lon": 5.0, "alt_m": 900.0}]
        raise ConnectionError("down")


def test_provider_failover_and_return(tmp_path):
    t = [0.0]
    e = new_engine([Station("n", 52, 5)], tmp_path / "c.sqlite")
    p = _FakePoller({"adsb.lol": False, "airplanes.live": True})
    ing = AdsbIngester(e, p, AdsbStore(), fallback="airplanes.live", clock=lambda: t[0])

    def go(n):
        for _ in range(n):
            t[0] += 10
            ing.step()
    go(5)
    assert p.asked == ["adsb.lol"] * 3 + ["airplanes.live"] * 2 and e.last_poll["ok"]
    t[0] += 700
    go(2)                                                                 # tries the first choice, still down, goes back
    assert p.asked[5:] == ["adsb.lol", "airplanes.live"]
    p.script["adsb.lol"] = True
    t[0] += 700
    go(2)
    assert p.asked[7:] == ["adsb.lol", "adsb.lol"]
    assert [ok for _, ok, _ in e.store.polls(0)].count(False) == 4        # every failure is on record
    q = _FakePoller({"adsb.lol": False})
    alone = AdsbIngester(e, q, AdsbStore(), fallback="none", clock=lambda: t[0])
    for _ in range(7):
        t[0] += 10
        alone.step()
    assert set(q.asked) == {"adsb.lol"}


def test_live_tracks_split_legs_keep_order_and_trim():
    tr = []
    lt = LiveTracks(tr)
    row = {"icao24": "a", "lat": 52.0, "lon": 5.0, "alt_m": 100.0}
    lt.add([{**row, "t": t} for t in (0.0, 5.0, 15.0, 10.0, 10.0)])
    assert [p.t for p in tr[0].points] == [0, 5, 10, 15]
    lt.add([{**row, "t": 2000.0, "callsign": "X"}])                       # half an hour later: a new flight, not one long line
    assert len(tr) == 2 and tr[1].callsign == "X" and tr[0].position_at(1000.0) is None
    held = tr[0].points
    lt.trim(7.0)
    assert [p.t for p in tr[0].points] == [10, 15] and len(held) == 4     # a snapshot of the old list is untouched
    lt.trim(100.0)
    assert len(tr) == 1


def test_adsb_retention_spares_incidents():
    s = AdsbStore()
    s.add([{"icao24": "a", "t": float(t), "lat": 1.0, "lon": 1.0, "alt_m": 1.0} for t in range(0, 1000, 100)])
    assert s.prune(800.0, keep=[(250.0, 450.0)]) == 6
    assert [r["t"] for r in s.rows(0, 1e9)] == [300.0, 400.0, 800.0, 900.0]


# ---------------------------------------------------------------------- calibration, IDs, storage

def test_live_calibration_corrects_a_drifting_node_once(tmp_path):
    from skywatch.fusion.clock_prior import ClockPriors
    sc = generate(seed=5, duration_s=7200, n_adsb=140, n_noise=10)
    pri = ClockPriors(tmp_path / "cal.json")
    e = new_engine(sc.stations, tmp_path / "c.sqlite", clock_priors=pri)
    replay(e, sc)
    truth = sc.true_clock_offsets
    err = {n: abs(s.clock_offset_s - truth[n]) for n, s in e.stations.items()}
    assert e.out.calibration and err["node-B"] < abs(truth["node-B"])
    used = sum(b.n_passes for b in pri.beliefs.values())
    matched = sum(r.status == "matched" for r in e.out.results)
    assert 0 < used <= matched                                            # no pass counted twice


def test_replay_ids_stay_with_their_events(sc):
    out = run_fusion(sc.stations, sc.tracks, sc.events, calibrate=False)
    ev, st = {e.event_id: e for e in sc.events}, {s.node_id: s for s in out.stations}
    ids = IncidentIds()
    first = build_incidents(out.results, ev, st)
    ids.assign(first)
    assert {i.incident_id for i in first} == {f"INC-{k + 1:04d}" for k in range(len(first))}
    owner = {e: i.incident_id for i in first for e in i.event_ids}
    fewer = [r for r in out.results if r.event_id not in first[-1].event_ids and r.event_id not in first[0].event_ids]
    second = build_incidents(fewer, ev, st)
    ids.assign(second)
    assert all(owner[i.event_ids[0]] == i.incident_id for i in second)
    third = build_incidents(out.results, ev, st)
    ids.assign(third)
    assert {e: i.incident_id for i in third for e in i.event_ids} == owner
    assert len({i.incident_id for i in third}) == len(third)


def test_failed_transaction_does_not_poison_the_connection(tmp_path):
    s = Store(tmp_path / "c.sqlite")
    with pytest.raises(sqlite3.Error):
        with s.tx() as db:
            db.execute("INSERT INTO meta VALUES ('a', '1')")
            db.execute("INSERT INTO nonsense VALUES (1)")
    assert s.meta("a") is None
    ev = AcousticEvent("n-1", "n", 1.0, {"jet": 1.0})
    s.add_event(ev, Station("n", 1, 1), "d1")
    again = AcousticEvent("n-1", "n", 2.0, {"jet": 1.0})
    s.add_event(again, Station("n", 1, 1), "d2")                          # same ID, different event: kept under a new ID
    assert again.event_id == "n-1-2" and len(s.events()) == 2 and s.event_by_digest("d2") == "n-1-2"
    assert [s.next_incident_id(86_400.0 * d) for d in (1, 1, 2)] == ["INC-19700102-0001", "INC-19700102-0002", "INC-19700103-0001"]


def test_disk_error_during_a_final_decision_is_retried(sc, tmp_path, monkeypatch):
    e = _engine(sc, tmp_path / "c.sqlite")
    ev = next(x for x in sc.events if x.p_aircraft > 0.9)
    e.ingest(ev, sc.stations[0] if ev.node_id == "node-A" else next(s for s in sc.stations if s.node_id == ev.node_id))
    real = e.store.upsert_incidents

    def full(*a, **k):
        raise sqlite3.OperationalError("database or disk is full")
    monkeypatch.setattr(e.store, "upsert_incidents", full)
    with pytest.raises(sqlite3.OperationalError):
        e.tick(ev.t_obs + 200)
    assert ev.event_id in e.pending and not e.store.decisions() and not e.out.incidents
    monkeypatch.setattr(e.store, "upsert_incidents", real)
    e.tick(ev.t_obs + 200)
    assert not e.pending and len(e.out.incidents) == 1 and len(e.store.decisions()) == 1
