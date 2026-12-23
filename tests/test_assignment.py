import itertools

import numpy as np

from skywatch.fusion.assignment import hungarian, resolve
from skywatch.fusion.matcher import FusionParams, decide, score_event
from skywatch.geo import destination
from skywatch.models import AcousticEvent, Station, Track, TrackPoint
from skywatch.pipeline import redecide, run_fusion
from skywatch.sim.synthetic import generate


def test_hungarian_matches_brute_force():
    rng = np.random.default_rng(0)
    for n, m in [(1, 1), (2, 3), (3, 3), (4, 6), (5, 5)]:
        cost = rng.random((n, m))
        cols = hungarian(cost)
        assert len(set(cols)) == n
        best = min(sum(cost[i, p[i]] for i in range(n)) for p in itertools.permutations(range(m), n))
        assert abs(sum(cost[i, cols[i]] for i in range(n)) - best) < 1e-9


def _pass(st, t_mid, north_km=3.0, icao="aaa111"):
    lat, lon = destination(st.lat, st.lon, 0, north_km * 1000)
    pts = [TrackPoint(t_mid + 5 * i, *destination(lat, lon, 90 if i >= 0 else 270, abs(i) * 5 * 120), 1500, 120, 90)
           for i in range(-60, 61)]
    return Track(icao, "T", "A1", pts)


def test_one_pass_explains_one_event():
    st = Station("n", 52.0, 5.0)
    tr = _pass(st, 1_000_000.0)
    p = FusionParams(joint_association=False, one_to_one=True)
    cands0 = score_event(AcousticEvent("x", "n", 1_000_000.0, {"prop": 1.0}), st, [tr], p)
    t_heard = 1_000_000.0 - cands0[0].dt_s
    # two prop-like peaks 6 s apart, both near the one predicted peak of the one aircraft
    evs = [AcousticEvent("a", "n", t_heard + 1.0, {"prop": 0.9, "jet": 0.1}),
           AcousticEvent("b", "n", t_heard + 7.0, {"prop": 0.9, "jet": 0.1})]
    scored = {e.event_id: (e, score_event(e, st, [tr], p)) for e in evs}
    greedy = [decide(e, c, p) for e, c in scored.values()]
    assert [r.icao24 for r in greedy] == ["aaa111", "aaa111"]          # both grab the same pass
    out = resolve(scored, greedy, p, decide)
    assert [r.icao24 for r in out].count("aaa111") == 1
    assert out[0].icao24 == "aaa111"                                    # the better-timed one keeps it
    assert out[1].status == "unknown" and "one-to-one" in out[1].notes[-1]


def test_separate_passes_of_one_aircraft_stay_separate():
    st = Station("n", 52.0, 5.0)
    p = FusionParams(joint_association=False, one_to_one=True)
    # same icao, two passes ten minutes apart (a helicopter circling, say)
    t1, t2 = 1_000_000.0, 1_000_600.0
    pts = _pass(st, t1).points[:61] + _pass(st, t2).points[60:]
    tr = Track("aaa111", "T", "A1", pts)
    evs = []
    for i, t in enumerate((t1, t2)):
        c = score_event(AcousticEvent("x", "n", t, {"prop": 1.0}), st, [tr], p)
        evs.append(AcousticEvent(f"e{i}", "n", t - c[0].dt_s, {"prop": 0.9}))
    scored = {e.event_id: (e, score_event(e, st, [tr], p)) for e in evs}
    greedy = [decide(e, c, p) for e, c in scored.values()]
    assert resolve(scored, greedy, p, decide) == greedy


def test_pipeline_flag_and_replay():
    sc = generate(seed=3, duration_s=1200)
    off = run_fusion(sc.stations, sc.tracks, sc.events, FusionParams(joint_association=False))
    on = run_fusion(sc.stations, sc.tracks, sc.events, FusionParams(joint_association=False, one_to_one=True))
    for out in (on,):
        used = {}
        for r in out.results:
            if r.status == "matched":
                ev = next(e for e in sc.events if e.event_id == r.event_id)
                key = (r.node_id, r.icao24, round(ev.t_obs - r.candidates[0].dt_s))
                assert not any(k[:2] == key[:2] and abs(k[2] - key[2]) <= 8 for k in used), key
                used[key] = r.event_id
    # replay (decision-only) reproduces the full run
    again = redecide(off.scored, FusionParams(joint_association=False, one_to_one=True))
    assert [(r.status, r.icao24) for r in again] == [(r.status, r.icao24) for r in on.results]
