import math

from skywatch.fusion.matcher import FusionParams, score_candidate
from skywatch.fusion.sound_delay import effective_c
from skywatch.geo import destination
from skywatch.models import AcousticEvent, Station, Track, TrackPoint
from skywatch.sim.synthetic import generate


def test_effective_c_headwind_tailwind():
    c0 = effective_c(15.0)
    # source due north of the node: sound travels south. A north wind (from 0) blows south -> faster.
    assert math.isclose(effective_c(15.0, 10.0, 0.0, 0.0), c0 + 10.0)
    assert math.isclose(effective_c(15.0, 10.0, 180.0, 0.0), c0 - 10.0)
    assert math.isclose(effective_c(15.0, 10.0, 90.0, 0.0), c0, abs_tol=1e-9)  # crosswind


def test_with_weather_copies_and_validates():
    p = FusionParams()
    q = p.with_weather({"temp_c": 5.0, "wind_speed_mps": 8, "wind_from_deg": 270, "cloud_base_m": 900})
    assert (q.temp_c, q.wind_speed_mps, q.wind_from_deg) == (5.0, 8.0, 270.0)
    assert p.wind_speed_mps == 0.0 and p.with_weather(None) is p
    assert p.with_weather({"temp_c": float("nan"), "wind_speed_mps": "x"}).temp_c == p.temp_c


def _overhead_track(st: Station, t_mid: float) -> Track:
    # eastbound jet passing 8 km north of the node at 10 km altitude
    lat, lon = destination(st.lat, st.lon, 0, 8000)
    pts = []
    for i in range(-60, 61):
        la, lo = destination(lat, lon, 90 if i >= 0 else 270, abs(i) * 5 * 230)
        pts.append(TrackPoint(t_mid + 5 * i, la, lo, 10_000, 230, 90))
    return Track("abc123", "TEST1", "A3", pts)


def test_matcher_uses_wind_along_path():
    st = Station("n", 52.0, 5.0)
    tr = _overhead_track(st, 1_000_000.0)
    r = math.hypot(8000, 10_000)
    still = FusionParams()
    windy = still.with_weather({"wind_speed_mps": 12.0, "wind_from_deg": 0.0})  # blows from the source toward the node
    t_obs_true = 1_000_000.0 + r / windy.c_along(0.0)
    ev = AcousticEvent("e", "n", t_obs_true, {"jet": 0.9, "prop": 0.1})
    c_still, c_windy = score_candidate(ev, st, tr, still), score_candidate(ev, st, tr, windy)
    assert c_still and c_windy
    assert abs(c_windy.dt_s) < 0.3 < abs(c_still.dt_s)       # wind explains the early arrival
    assert c_windy.sound_delay_s < c_still.sound_delay_s


def test_scenario_weather_is_per_seed_and_does_not_reshuffle():
    a, b = generate(seed=1), generate(seed=2)
    assert a.context["weather"] != b.context["weather"]
    assert 1.0 <= a.context["weather"]["wind_speed_mps"] <= 12.0
    # the weather has its own RNG stream: the number of tracks and events is unchanged across runs
    assert len(generate(seed=1).events) == len(a.events)
