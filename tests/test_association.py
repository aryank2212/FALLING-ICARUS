import itertools

import numpy as np

from skywatch.eval.metrics import evaluate, merge
from skywatch.eval.robustness import INDEPENDENT, paired_bootstrap, wrong_aircraft_rate
from skywatch.fusion.association import CONTEXT_S, associate, marginals
from skywatch.fusion.matcher import FusionParams, decide, score_event
from skywatch.geo import destination
from skywatch.models import AcousticEvent, Station, Track, TrackPoint
from skywatch.pipeline import decide_live, redecide, run_fusion
from skywatch.sim.synthetic import generate

T0 = 1_000_000.0
PROP = {"prop": 0.9, "jet": 0.1}
ST = Station("n", 52.0, 5.0)


def _pass(t_mid, icao="aaa111", north_km=3.0):
    lat, lon = destination(ST.lat, ST.lon, 0, north_km * 1000)
    pts = [TrackPoint(t_mid + 5 * i, *destination(lat, lon, 90 if i >= 0 else 270, abs(i) * 5 * 120), 1500, 120, 90)
           for i in range(-60, 61)]
    return Track(icao, icao.upper(), "A1", pts)


def _heard(tr, t):
    """Node time at which the pass around ``t`` is loudest."""
    return t - score_event(AcousticEvent("x", "n", t, {"prop": 1.0}), ST, [tr], FusionParams())[0].dt_s


def _scored(evs, tracks, p):
    return {e.event_id: (e, score_event(e, ST, tracks, p)) for e in evs}


def _exact(odds):
    """P(pass i caused event j) by enumerating every one-to-one explanation."""
    n, m = odds.shape
    post, total = np.zeros((n, m)), 0.0
    for causes in itertools.product(range(-1, n), repeat=m):
        used = [c for c in causes if c >= 0]
        if len(used) != len(set(used)):
            continue
        w = float(np.prod([odds[c, j] for j, c in enumerate(causes) if c >= 0]))
        total += w
        for j, c in enumerate(causes):
            if c >= 0:
                post[c, j] += w
    return post / total


def test_belief_propagation_matches_enumeration():
    rng = np.random.default_rng(1)
    for n, m in [(1, 1), (1, 3), (2, 2), (3, 3), (4, 3)]:
        odds = rng.lognormal(0, 1.5, (n, m))
        mu = marginals(odds)
        got = mu / (1 + mu.sum(axis=0))
        # exact on trees, a close approximation when passes and events form loops
        assert np.abs(got - _exact(odds)).max() < (1e-6 if min(n, m) == 1 else 0.12)


def test_one_pass_explains_one_event_and_the_better_fit_wins():
    p = FusionParams()
    tr = _pass(T0)
    t = _heard(tr, T0)
    evs = [AcousticEvent("a", "n", t + 1, PROP), AcousticEvent("b", "n", t + 14, PROP)]
    scored = _scored(evs, [tr], p)
    assert [decide(e, c, p).icao24 for e, c in scored.values()] == ["aaa111", "aaa111"]   # each alone takes it
    a, b = associate(scored, p)
    assert (a.status, a.icao24) == ("matched", "aaa111")
    assert b.status == "unknown" and any("fits another event" in n for n in b.notes)


def test_two_passes_of_one_aircraft_explain_two_events():
    p = FusionParams()
    t1, t2 = T0, T0 + 600
    # flies past, turns and comes back closer: the first, more distant pass must not be compared with the second
    tr = Track("aaa111", "T", "A1", _pass(t1, north_km=3.0).points[:91] + _pass(t2, north_km=2.0).points[30:])
    evs = [AcousticEvent(f"e{i}", "n", _heard(_pass(t, north_km=km), t), PROP) for i, (t, km) in enumerate(((t1, 3.0), (t2, 2.0)))]
    res = associate(_scored(evs, [tr], p), p)
    assert [r.icao24 for r in res] == ["aaa111", "aaa111"]
    assert max(abs(r.candidates[0].dt_s) for r in res) < 1.0


def test_circling_helicopter_is_matched_on_every_pass():
    """Circles of 1 km radius that drift away from the node, one lap every two minutes. Taking only the
    closest approach of the last 400 s compared later, slightly wider laps with an earlier one."""
    p = FusionParams()
    lat, lon = destination(ST.lat, ST.lon, 0, 1500)
    pts = []
    for t in range(0, 901, 5):   # 0.05 rad/s circle drifting slowly away from the node
        c = destination(lat, lon, 0, 0.5 * t)
        pts.append(TrackPoint(T0 + t, *destination(*c, np.degrees(0.0524 * t) % 360, 1000), 300, 50, 0))
    tr = Track("he1100", "HELI", "A7", pts)
    from skywatch.fusion.sound_delay import approaches, closest_approach
    passes = approaches(tr, ST, p.c)
    assert len(passes) >= 6
    evs = [AcousticEvent(f"h{i}", "n", a.t_heard, {"helicopter": 0.9, "road": 0.1}) for i, a in enumerate(passes)]
    res = associate(_scored(evs, [tr], p), p)
    assert {r.icao24 for r in res} == {"he1100"}
    closest_only = [closest_approach(tr, ST, p.c, e.t_obs - 400, e.t_obs + 30) for e in evs]
    assert sum(abs(e.t_obs - a.t_heard) > 60 for e, a in zip(evs, closest_only)) >= 5    # what this replaced
    assert max(abs(r.candidates[0].dt_s) for r in res) < 3.0


def test_noise_competes_with_a_nearby_aircraft():
    p = FusionParams()
    tr = _pass(T0, north_km=6.0)
    t = _heard(tr, T0)
    bird = AcousticEvent("bird", "n", t + 25, {"bird": 0.75, "prop": 0.25})
    r = associate(_scored([bird], [tr], p), p)[0]
    assert r.status == "noise" and r.p_noise is not None and r.p_noise >= p.noise_posterior and r.icao24 is None
    # a good time fit is not enough when the sound is doubtful; the limit for naming an aircraft is stricter
    faint = AcousticEvent("faint", "n", t + 15, {"bird": 0.75, "prop": 0.25})
    r = associate(_scored([faint], [tr], p), p)[0]
    assert r.status == "noise" and p.match_noise_limit <= r.p_noise < p.noise_posterior and "timing fits" in r.notes[-1]
    clear = AcousticEvent("prop", "n", t, {"prop": 0.95, "bird": 0.05})
    assert associate(_scored([clear], [tr], p), p)[0].status == "matched"


def test_no_tracks_at_all():
    p = FusionParams()
    evs = [AcousticEvent("d", "n", T0, {"drone": 0.95, "bird": 0.05}), AcousticEvent("w", "n", T0 + 9, {"wind": 1.0})]
    assert [r.status for r in associate(_scored(evs, [], p), p)] == ["unknown", "noise"]
    assert associate({}, p) == []


def test_only_events_within_a_minute_compete():
    """The fixed window is what lets live mode decide for good after a wait and still equal a full re-run."""
    p = FusionParams()
    sc = generate(seed=31)
    st = {s.node_id: s for s in sc.stations}
    scored = {e.event_id: (e, score_event(e, st[e.node_id], sc.tracks, p)) for e in sc.events}
    full = {r.event_id: r.to_dict() for r in associate(scored, p)}
    for ev in sc.events[::7]:
        near = {k: v for k, v in scored.items() if v[0].node_id == ev.node_id and abs(v[0].t_obs - ev.t_obs) <= CONTEXT_S}
        assert associate(near, p, only=[ev.event_id])[0].to_dict() == full[ev.event_id]


def test_live_event_can_take_a_pass_from_an_earlier_one():
    p = FusionParams()
    tr = _pass(T0)
    t = _heard(tr, T0)
    early, true = AcousticEvent("early", "n", t - 13, PROP), AcousticEvent("true", "n", t, PROP)
    scored, results = _scored([early], [tr], p), []
    assert decide_live(scored, results, "early", p).status == "matched"
    scored.update(_scored([true], [tr], p))
    assert decide_live(scored, results, "true", p).icao24 == "aaa111"
    assert [(r.event_id, r.status) for r in results] == [("early", "unknown"), ("true", "matched")]
    # the live path ends where a full re-run would
    assert [r.status for r in associate(scored, p)] == ["unknown", "matched"]


def test_beats_the_older_matcher_and_replays():
    old, new = [], []
    for s in (31, 32, 33):
        sc = generate(seed=s)
        out = run_fusion(sc.stations, sc.tracks, sc.events, weather=sc.context["weather"])
        assert redecide(out.scored, out.params) == out_without_chain_notes(out)
        q = FusionParams.from_dict(INDEPENDENT)
        old.append(evaluate(sc.events, redecide(out.scored, q)))
        new.append(evaluate(sc.events, out.results))
    a, b = merge(old), merge(new)
    assert b["track_matching"]["f1"] > a["track_matching"]["f1"]
    assert wrong_aircraft_rate(b) < wrong_aircraft_rate(a)
    boot = paired_bootstrap(old, new, n=50)
    lo, hi = boot["track_f1"]["diff_ci"]
    assert lo <= boot["track_f1"]["diff"] <= hi


def out_without_chain_notes(out):
    for r in out.results:
        r.notes = [n for n in r.notes if not n.startswith("chained across")]
    return out.results


def test_doppler_survives_a_position_jump():
    from skywatch.fusion.doppler import predicted_ratio
    tr = _pass(T0)
    for pt in tr.points[61:]:   # spoofed: suddenly 25 km closer than physics allows
        pt.lat, pt.lon = ST.lat, ST.lon
    for t in range(-20, 21):
        r = predicted_ratio(tr, ST, T0 + t, 340.0)
        assert r is None or r > 0
