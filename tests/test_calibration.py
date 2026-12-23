from skywatch.cli import main
from skywatch.eval.calibration import ece, fit_temperature, reliability, summary
from skywatch.fusion.matcher import FusionParams
from skywatch.pipeline import redecide, run_fusion
from skywatch.sim.synthetic import generate


def test_reliability_and_ece():
    perfect = [(0.8, True)] * 8 + [(0.8, False)] * 2
    assert ece(perfect) == 0.0
    over = [(0.9, True)] * 5 + [(0.9, False)] * 5
    assert abs(ece(over) - 0.4) < 1e-9
    bins = reliability([(0.05, False), (0.95, True), (1.0, True)])
    assert [b["n"] for b in bins] == [1, 2] and bins[-1]["frac_true"] == 1.0
    assert ece([]) == 0.0


def test_temperature_preserves_ranking_and_softens():
    sc = generate(seed=2, duration_s=900)
    # a property of the one-event-at-a-time matcher; joint association can re-rank when rivals soften
    out = run_fusion(sc.stations, sc.tracks, sc.events, FusionParams(joint_association=False))
    hot = redecide(out.scored, FusionParams(joint_association=False, temperature=3.0))
    for a, b in zip(out.results, hot):
        distinct = len(a.candidates) < 2 or a.candidates[0].posterior > a.candidates[1].posterior + 1e-3
        if a.candidates and b.candidates and distinct:   # 4-decimal rounding makes tiny posteriors tie
            assert a.candidates[0].icao24 == b.candidates[0].icao24
            # softening moves mass away from the most likely hypothesis (a track or the null)
            assert max(b.candidates[0].posterior, b.p_unknown) <= max(a.candidates[0].posterior, a.p_unknown) + 1e-4


def test_fit_recovers_known_miscalibration():
    sc = [generate(seed=s, duration_s=1200) for s in (1, 2)]
    old = FusionParams(joint_association=False)
    outs = [run_fusion(s.stations, s.tracks, s.events, old) for s in sc]
    t, curve = fit_temperature([o.scored for o in outs], old, grid=[0.5, 1.0, 2.0])
    assert t == 1.0 and len(curve) == 3                 # the shipped model is calibrated on its generator
    # sharpening the likelihoods 3x makes the model over-confident: calibration error goes up
    bad = FusionParams(joint_association=False, temperature=1 / 3)
    s = summary([(x.events, redecide(o.scored, bad)) for x, o in zip(sc, outs)])
    s1 = summary([(x.events, o.results) for x, o in zip(sc, outs)])
    assert s["match"]["ece"] > s1["match"]["ece"]


def test_joint_association_is_scored_too():
    sc = generate(seed=1, duration_s=1200)
    out = run_fusion(sc.stations, sc.tracks, sc.events)
    t, curve = fit_temperature([out.scored], out.params, grid=[1.0, 4.0])
    assert t == 1.0 and dict(curve)[1.0] < dict(curve)[4.0]     # flattening the evidence hurts


def test_cli(capsys):
    assert main(["calibration", "--seeds", "1", "--fit"]) == 0
    out = capsys.readouterr().out
    assert "fitted temperature" in out and "ECE=" in out
