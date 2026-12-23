import math

import numpy as np

from skywatch.fusion.doppler import measure_ratio, min_speed, predicted_ratio
from skywatch.fusion.matcher import FusionParams, decide, score_event
from skywatch.geo import destination
from skywatch.models import AcousticEvent, Station, Track, TrackPoint
from skywatch.sim.synthetic import generate

C = 340.0


def _line(st, speed, offset_m, alt, t_mid=1000.0):
    lat, lon = destination(st.lat, st.lon, 0, offset_m)
    pts = [TrackPoint(t_mid + i, *destination(lat, lon, 90 if i >= 0 else 270, abs(i) * speed), alt, speed, 90)
           for i in range(-120, 121)]
    return Track("aaaaaa", "T", "A1", pts)


def test_predicted_ratio_physics():
    st = Station("n", 52.0, 5.0)
    slow, fast = _line(st, 10, 50, 50), _line(st, 60, 50, 50)
    r_slow, r_fast = predicted_ratio(slow, st, 1000.0, C), predicted_ratio(fast, st, 1000.0, C)
    assert 1.0 < r_slow < 1.07 < r_fast
    # head-on limit: |dR/dt| -> v, r -> (c+v)/(c-v)
    assert r_fast < (C + 60) / (C - 60)
    assert math.isclose(min_speed((C + 60) / (C - 60), C), 60, rel_tol=1e-9)
    assert min_speed(0.98) == 0.0
    far = _line(st, 60, 20_000, 10_000)
    assert predicted_ratio(far, st, 1000.0, C) < r_fast            # distant passes shift little


def test_measure_ratio_from_synthesised_pass():
    sr, f0, v, d = 8000, 400.0, 40.0, 30.0
    t = np.arange(0, 40, 1 / sr)
    x_src = v * (t - 20)                                          # source passes at t=20 s, d metres away
    rng_ = np.hypot(x_src, d)
    rr = v * x_src / rng_
    f_obs = f0 * C / (C + rr)
    sig = np.sin(2 * np.pi * np.cumsum(f_obs) / sr) * (1 / (1 + rng_ / 50))
    r = measure_ratio(sig.astype(np.float32), sr, 20 * sr)
    rr8 = v * v * 8 / math.hypot(v * 8, d)
    expected = (C + rr8) / (C - rr8)
    assert r is not None and abs(r - expected) / expected < 0.01
    assert measure_ratio(np.random.default_rng(0).normal(size=40 * sr).astype(np.float32), sr, 20 * sr) is None


def test_matcher_term_prefers_consistent_track():
    st = Station("n", 52.0, 5.0)
    slow, fast = _line(st, 15, 300, 120), _line(st, 70, 300, 120)
    fast.icao24 = "bbbbbb"
    p = FusionParams(use_doppler=True)
    r_fast = predicted_ratio(fast, st, 1000.0, p.c)
    ev0 = AcousticEvent("e", "n", 1000.0 + 330 / p.c, {"prop": 0.9, "helicopter": 0.1})
    c0 = {c.icao24: c for c in score_event(ev0, st, [slow, fast], p)}
    ev = AcousticEvent("e", "n", ev0.t_obs, ev0.class_probs, doppler_ratio=r_fast, doppler_sigma=0.02)
    c1 = {c.icao24: c for c in score_event(ev, st, [slow, fast], p)}
    assert c1["bbbbbb"].ll_doppler > c1["aaaaaa"].ll_doppler and c1["bbbbbb"].predicted_doppler
    assert c0["aaaaaa"].ll_doppler == 0.0
    off = {c.icao24: c for c in score_event(ev, st, [slow, fast], FusionParams())}  # default off
    assert off["bbbbbb"].ll_doppler == 0.0
    r = decide(ev, list(c1.values()), p)
    assert r.icao24 == "bbbbbb"


def test_sim_events_carry_ratios_and_unknown_note():
    sc = generate(seed=3)
    with_r = [e for e in sc.events if e.doppler_ratio]
    assert 0.1 < len(with_r) / len(sc.events) < 0.6
    drones = [e.doppler_ratio for e in with_r if e.truth and "drone" in e.truth]
    assert all(r < 1.08 for r in drones)
    ev = AcousticEvent("u", "n", 0.0, {"drone": 0.9}, doppler_ratio=1.05)
    assert any("at least" in n for n in decide(ev, [], FusionParams()).notes)
