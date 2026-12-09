import math

from conftest import straight_track
from skywatch.fusion.anomaly import build_incidents
from skywatch.fusion.calibration import estimate_offsets
from skywatch.fusion.chaining import build_chains, predict_arrivals
from skywatch.fusion.crossmodal import CameraModel, check
from skywatch.fusion.gnss import check_track, interference_map
from skywatch.fusion.matcher import FusionParams, match_event
from skywatch.fusion.sound_delay import closest_approach, effective_c, emission_time
from skywatch.fusion.tdoa import locate
from skywatch.geo import angle_diff_deg, destination, haversine_m, speed_of_sound
from skywatch.models import AcousticEvent, Station
from skywatch.pipeline import redecide, run_fusion


def probs(cls, p=0.8):
    others = ["jet", "prop", "helicopter", "drone", "bird", "wind", "road"]
    others.remove(cls)
    return {cls: p, **{o: (1 - p) / len(others) for o in others}}


def test_speed_of_sound():
    assert abs(speed_of_sound(20) - 343.2) < 0.5


def test_emission_time_solves_delay_equation(station):
    tr = straight_track("abc123", 52.0, 5.0, 90, 200, 10_000, 1000.0)
    em = emission_time(tr, station, 1030.0, c=340.0)
    # t_e + R(t_e)/c == t_obs
    assert abs(em.t_emit + tr.slant_range_m(em.t_emit, station) / 340.0 - 1030.0) < 0.01
    assert 29 < em.delay_s < 31  # ~10 km slant range


def test_closest_approach_overhead(station):
    tr = straight_track("abc123", 52.0, 5.0, 45, 150, 3000, 500.0)
    cpa = closest_approach(tr, station, c=340.0)
    assert abs(cpa.t_cpa - 500.0) < 1.0 and abs(cpa.range_m - 3000) < 5
    assert abs(cpa.t_heard - (500 + 3000 / 340)) < 1.0


def test_wind_changes_effective_c():
    # source due north (bearing 0), sound travels south; a north wind (from 0) blows south -> faster
    assert effective_c(15, 10, 0, 0) > effective_c(15, 0, 0, 0) > effective_c(15, 10, 180, 0)


def test_match_correct_track_and_reject_distractor(station):
    p = FusionParams()
    target = straight_track("aaaaaa", 52.0, 5.0, 90, 200, 2000, 1000.0, category="A3")
    distractor = straight_track("bbbbbb", 52.0, 5.0, 0, 200, 2000, 1400.0, category="A3")
    t_obs = 1000.0 + 2000 / p.c
    ev = AcousticEvent("e1", station.node_id, t_obs, probs("jet"))
    r = match_event(ev, station, [target, distractor], p)
    assert r.status == "matched" and r.icao24 == "aaaaaa" and r.confidence > 0.9
    c = r.candidates[0]
    assert abs(c.dt_s) < 0.5 and c.ll_time != 0 and c.ll_class != 0  # evidence breakdown present


def test_no_track_means_unknown(station):
    ev = AcousticEvent("e2", station.node_id, 5000.0, probs("drone", 0.85))
    r = match_event(ev, station, [], FusionParams())
    assert r.status == "unknown" and r.p_unknown == 1.0


def test_noise_gate(station):
    ev = AcousticEvent("e3", station.node_id, 5000.0, probs("wind", 0.85))
    assert match_event(ev, station, [], FusionParams()).status == "noise"


def test_bearing_uses_emission_position_not_current(station):
    """A fast, distant jet has moved a lot by the time its sound arrives; the bearing
    must be compared with where it WAS, which is what the matcher predicts."""
    p = FusionParams()
    tr = straight_track("cccccc", 52.0, 5.0, 90, 240, 9000, 1000.0, cpa_offset_m=3000)
    t_obs = 1000.0 + tr.slant_range_m(1000.0, station) / p.c
    c = match_event(AcousticEvent("e4", station.node_id, t_obs, probs("jet")), station, [tr], p).candidates[0]
    em = emission_time(tr, station, t_obs, p.c)
    assert abs(angle_diff_deg(c.predicted_bearing_deg, tr.bearing_from(em.t_emit, station))) < 0.5
    assert abs(angle_diff_deg(tr.bearing_from(t_obs, station), tr.bearing_from(em.t_emit, station))) > 20


def test_calibration_recovers_offset():
    p = FusionParams()
    st = Station("n", 52.0, 5.0)
    tracks, events = [], []
    for k in range(12):
        tr = straight_track(f"{k:06x}", 52.0, 5.0, 30 * k, 180, 1500 + 100 * k, 1000.0 + 600 * k, category="A3")
        tracks.append(tr)
        events.append(AcousticEvent(f"e{k}", "n", 1000.0 + 600 * k + tr.slant_range_m(1000.0 + 600 * k, st) / p.c + 3.0, probs("jet")))
    out = run_fusion([st], tracks, events, p)
    assert abs(out.stations[0].clock_offset_s - 3.0) < 0.6


def test_calibration_abstains_without_evidence():
    assert estimate_offsets([]) == {}


def test_chaining_combines_stations():
    p = FusionParams()
    a, b = Station("A", 52.0, 5.0), Station("B", *destination(52.0, 5.0, 90, 6000))
    tr = straight_track("dddddd", 52.0, 5.0, 90, 200, 1500, 1000.0, span=600)
    evs = []
    for st in (a, b):
        cpa = closest_approach(tr, st, p.c)
        evs.append(AcousticEvent(f"{st.node_id}-1", st.node_id, cpa.t_heard, probs("jet")))
    out = run_fusion([a, b], [tr], evs, p, calibrate=False)
    chain = next(c for c in out.chains if c.icao24 == "dddddd")
    assert chain.stations == ["A", "B"] and chain.combined_confidence >= max(chain.per_station_confidence)
    arr = predict_arrivals(tr, [a, b], p)
    assert [x.node_id for x in arr] == ["A", "B"]  # eastbound: A before B


def test_drone_corroboration_respects_hearing_radius():
    a, b = Station("A", 52.0, 5.0), Station("B", *destination(52.0, 5.0, 90, 6000))
    from skywatch.fusion.matcher import MatchResult
    evs = {"a": AcousticEvent("a", "A", 1000, probs("drone")), "b": AcousticEvent("b", "B", 1060, probs("drone"))}
    rs = [MatchResult(e, n, "unknown", 0.9, 0.9, 0.8, "drone", "drone", None, None, [], -5.0) for e, n in (("a", "A"), ("b", "B"))]
    # a drone (<= 45 m/s, heard < 600 m) cannot cover 6 km in 60 s -> two separate incidents
    assert len(build_incidents(rs, evs, {"A": a, "B": b})) == 2
    evs["b"].t_obs = 1200  # 200 s later: 45*200 = 9 km, now plausible
    incs = build_incidents(rs, evs, {"A": a, "B": b})
    assert len(incs) == 1 and incs[0].corroborated


def test_gnss_flags_spoofed_jump():
    tr = straight_track("eeeeee", 52.0, 5.0, 90, 200, 9000, 1000.0, step=5)
    for p in tr.points[50:55]:
        p.lat, p.lon = destination(p.lat, p.lon, 0, 30_000)
    rep = check_track(tr)
    assert rep.plausibility < 0.6 and any(f.kind == "position_jump" for f in rep.flags)
    clean = check_track(straight_track("ffffff", 52.0, 5.0, 90, 200, 9000, 1000.0, step=5))
    assert clean.plausibility == 1.0 and not clean.flags


def test_interference_map():
    trs = []
    for k in range(4):
        t = straight_track(f"{k:06x}", 52.0, 5.0, 90 * k, 200, 9000, 1000.0, span=20)
        for p in t.points:
            p.nic = 0
        trs.append(t)
    cells = interference_map(trs)
    assert cells and cells[0].n_aircraft_degraded == 4


def test_tdoa_locates_source():
    nodes = [(52.0, 5.0), destination(52.0, 5.0, 90, 800), destination(52.0, 5.0, 0, 800), destination(52.0, 5.0, 45, 1100)]
    src = destination(52.0, 5.0, 60, 400)
    times = [haversine_m(*src, *n) / 343.0 for n in nodes]
    fix = locate(nodes, times)
    assert haversine_m(fix.lat, fix.lon, *src) < 5 and fix.residual_rms_m < 1


def test_crossmodal():
    cam = CameraModel(heading_deg=90, hfov_deg=60, width_px=1920)
    ok = check(950, 970, cam, 3000, 90, "jet")  # 35 m span at 3 km ~ 0.67 deg ~ 21 px
    assert ok.consistent
    bad = check(900, 1200, cam, 3000, 120, "jet")
    assert not bad.consistent and len(bad.reasons) == 2


def test_redecide_matches_full_run(scenario):
    p = FusionParams()
    out = run_fusion(scenario.stations, scenario.tracks, scenario.events, p)
    again = redecide(out.scored, p)
    assert [r.status for r in again] == [r.status for r in out.results]
