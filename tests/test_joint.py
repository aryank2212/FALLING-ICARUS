from skywatch.fusion.matcher import FusionParams, decide
from skywatch.pipeline import redecide, run_fusion
from skywatch.sim.synthetic import generate


def test_zero_weight_is_identity_and_bonus_only_adds():
    sc = generate(seed=4, duration_s=1200)
    out = run_fusion(sc.stations, sc.tracks, sc.events, FusionParams(joint_association=False))
    base = redecide(out.scored, FusionParams(joint_association=False))
    assert [(r.status, r.icao24) for r in base] == [(r.status, r.icao24) for r in out.results]
    joint = redecide(out.scored, FusionParams(joint_association=False, joint_weight=0.5))
    changed = [(a, b) for a, b in zip(base, joint) if (a.status, a.icao24) != (b.status, b.icao24)]
    assert changed                                                   # corroboration moves some decisions
    for a, b in zip(base, joint):                                    # ... and only ever lowers p(unknown)
        assert b.p_unknown <= a.p_unknown + 1e-9
    assert any("joint multi-node" in n for r in joint for n in r.notes)
    assert decide is not None
