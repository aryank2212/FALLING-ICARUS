from skywatch.fusion.tdoa_fusion import find_fixes
from skywatch.geo import destination, haversine_m
from skywatch.models import AcousticEvent, Station
from skywatch.pipeline import run_fusion
from skywatch.sim.mesh import generate_mesh, score


def _ring():
    c0 = Station("c", 52.0, 5.0, 2.0)
    return [c0] + [Station(f"m{k}", *destination(52.0, 5.0, k * 90.0, 250), 2.0) for k in range(4)]


def test_single_source_fix_and_ellipse():
    st = _ring()
    src = destination(52.0, 5.0, 30, 80)
    c = 343.0
    evs = [AcousticEvent(f"{s.node_id}-1", s.node_id, 100.0, {"drone": 1.0},
                         t_onset=10.0 + ((haversine_m(s.lat, s.lon, *src)) ** 2 + 48 ** 2) ** 0.5 / c, onset_sigma_s=0.001)
           for s in st]
    fx = find_fixes(evs, {s.node_id: s for s in st}, c)
    assert len(fx) == 1
    f = fx[0]
    err = haversine_m(f.lat, f.lon, *src)
    assert err < 5 and err <= f.ellipse_a_m and len(f.nodes) == 5
    # far-apart, unrelated onsets do not make a fix
    evs2 = [AcousticEvent("x1", "c", 0, {"drone": 1}, t_onset=1.0), AcousticEvent("x2", "m0", 0, {"drone": 1}, t_onset=3.0),
            AcousticEvent("x3", "m1", 0, {"drone": 1}, t_onset=5.0)]
    assert find_fixes(evs2, {s.node_id: s for s in st}, c) == []


def test_mesh_study_is_accurate_and_calibrated():
    ms = generate_mesh(seed=7)
    sc = ms.scenario
    out = run_fusion(sc.stations, sc.tracks, sc.events, weather=sc.context["weather"], calibrate=False)
    s = score(ms, out.tdoa_fixes)
    assert s["fixes"] >= 0.8 * s["groups_with_3plus_nodes"]
    assert s["median_error_m"] < 10 and s["inside_95pct_ellipse"] >= 0.9
    assert out.to_dict()["tdoa_fixes"] and "truth" not in str(out.to_dict()["tdoa_fixes"])


def test_no_onsets_no_fixes():
    from skywatch.sim.synthetic import generate
    sc = generate(seed=2, duration_s=600)
    assert run_fusion(sc.stations, sc.tracks, sc.events).tdoa_fixes == []
