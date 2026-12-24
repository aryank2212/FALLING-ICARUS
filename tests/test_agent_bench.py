from skywatch.eval.agent_bench import AGENT_GATES, GATE_BASELINE, ece, gate_metrics, leaderboard_md, report_verdict, run_brain
from skywatch.eval.gate import compare, load_baseline


def test_report_verdict_mapping():
    assert report_verdict("Non-cooperative drone (no ADS-B)") == ("uncooperative", "drone")
    assert report_verdict("Non-cooperative helicopter (no ADS-B)") == ("uncooperative", "helicopter")
    assert report_verdict("A known ADS-B aircraft, mis-timed or mis-classified") == ("known_adsb", None)
    assert report_verdict("Non-aircraft noise (wind, road, birds)") == ("noise", None)
    assert report_verdict("unresolved") == ("unresolved", None)
    assert report_verdict("aliens") == ("other", None)


def test_ece_is_zero_for_honest_and_large_for_overconfident():
    assert ece([(0.75, True)] * 3 + [(0.75, False)]) == 0
    assert ece([(0.95, False)] * 10) > 0.9


def test_scripted_brain_scores_and_unknown_brain_is_skipped(monkeypatch):
    monkeypatch.setenv("SKYWATCH_OFFLINE", "1")
    r = run_brain("scripted", [101], max_incidents=4)
    assert r["incidents"] == 4 and r["accuracy"] >= 0.5 and r["est_tokens_per_report"] > 0
    assert r["citation_precision"] == 1.0 and r["grounded_claims"] == 1.0
    assert set(AGENT_GATES) <= set(gate_metrics(r)) and set(AGENT_GATES) <= set(load_baseline(GATE_BASELINE)["metrics"])
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    g = run_brain("gemini", [101], max_incidents=1)
    assert "skipped" in g
    md = leaderboard_md([r, g], [101])
    assert "| scripted | 4 |" in md and "skipped" in md
    header, row = (line.count("|") for line in md.splitlines() if line.startswith(("| brain", "| scripted")))
    assert header == row


def test_gate_fails_on_worse_calibration():
    base = load_baseline(GATE_BASELINE)
    cur = dict(base["metrics"])
    assert compare(base, cur, base["seeds"], gates=AGENT_GATES).ok
    cur["brier"] += 0.05
    assert not compare(base, cur, base["seeds"], gates=AGENT_GATES).ok
