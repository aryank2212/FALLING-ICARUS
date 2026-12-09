from skywatch.eval.agent_bench import leaderboard_md, report_kind, run_brain


def test_report_kind_mapping():
    assert report_kind("Non-cooperative drone (no ADS-B)") == "drone"
    assert report_kind("Non-cooperative helicopter (no ADS-B)") == "helicopter"
    assert report_kind("A known ADS-B aircraft, mis-timed or mis-classified") == "adsb"
    assert report_kind("Non-aircraft noise (wind, road, birds)") == "noise"
    assert report_kind("unresolved") == "unresolved"


def test_scripted_brain_scores_and_unknown_brain_is_skipped(monkeypatch):
    monkeypatch.setenv("SKYWATCH_OFFLINE", "1")
    r = run_brain("scripted", [101], max_incidents=4)
    assert r["incidents"] == 4 and 0 <= r["accuracy"] <= 1 and r["est_tokens_per_report"] > 0
    assert r["accuracy"] >= 0.5          # regression floor for the scripted baseline on this seed
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    g = run_brain("gemini", [101], max_incidents=1)
    assert "skipped" in g
    md = leaderboard_md([r, g], [101])
    assert "| scripted | 4 |" in md and "skipped" in md
