import math

from skywatch.fusion.calibration import NodeCalibration
from skywatch.fusion.clock_prior import ClockBelief, ClockPriors
from skywatch.ingest.replay import Session
from skywatch.models import Station


def test_kalman_update_and_drift():
    b = ClockBelief("n")
    b1 = b.update(3.0, 1.0, 4, now=0.0, drift_var_s2_per_h=0.01)
    assert 2.8 < b1.mean_s < 3.0 and b1.var_s2 < 1.0          # data dominates an uninformed prior
    b2 = b1.update(3.0, 1.0, 4, now=0.0, drift_var_s2_per_h=0.01)
    assert b2.var_s2 < b1.var_s2 and math.isclose(b2.mean_s, 3.0, abs_tol=0.15)
    later = b2.predicted(now=10 * 3600, drift_var_s2_per_h=0.01)
    assert math.isclose(later.var_s2, b2.var_s2 + 0.1, rel_tol=1e-6) and later.mean_s == b2.mean_s


def test_priors_persist_and_gate_on_certainty(tmp_path):
    p = ClockPriors(tmp_path / "calibration.json", apply_below_std_s=1.0)
    assert p.initial_offsets(now=0) == {}
    p.observe({"n1": NodeCalibration("n1", 3, 2.5, 3.0), "n2": NodeCalibration("n2", 20, -1.2, 0.2)}, now=0)
    p.save()
    q = ClockPriors(tmp_path / "calibration.json", apply_below_std_s=1.0)
    init = q.initial_offsets(now=0)
    assert "n1" not in init and math.isclose(init["n2"], -1.2, abs_tol=0.05)   # n1 still too uncertain
    assert "n2" not in q.initial_offsets(now=1e9)                                # long silence: belief decays


def test_persistent_calibration_beats_per_session():
    from skywatch.eval.clock_study import study
    r = study(days=10, minutes=30)
    last = r["rows"][-3:]
    assert sum(x["prior_mae_s"] for x in last) < sum(x["fresh_mae_s"] for x in last)
    assert r["prior_mae_s"] < r["fresh_mae_s"]


def test_dashboard_uses_priors_only_live(tmp_path):
    from skywatch.dashboard.app import create_app
    from skywatch.sim.synthetic import generate
    create_app(generate(seed=1, duration_s=900), data_dir=tmp_path, brain_kind="scripted")
    assert not (tmp_path / "calibration.json").exists()                # replays never write priors
    p = ClockPriors(tmp_path / "calibration.json")
    p.observe({"phone": NodeCalibration("phone", 30, 1.5, 0.1)}, now=__import__("time").time())
    p.save()
    app = create_app(Session([Station("phone", 52.0, 5.0)], [], [], {}, "live"), data_dir=tmp_path, brain_kind="scripted")
    assert abs(app.state.sky.out.stations[0].clock_offset_s - 1.5) < 0.01         # starts from the stored belief
