from skywatch.eval.audio_gate import LIMITS, SEEDS, check, main

GOOD = {"dominant_aircraft_recall": 0.7975, "audible_aircraft_recall": 0.2956, "events": 148,
        "duplicate_events": 4, "background_events": 0, "track_f1": 0.8503, "unknown_f1": 0.3077,
        "noise_false_alarm_rate": 0.0, "fused_class_accuracy": 0.7021}


def doc(**over):
    return {"seeds": list(SEEDS), "summary": {**GOOD, **over}}


def test_recorded_run_passes():
    ok, lines, failures = check(doc())
    assert ok and not failures
    assert lines[-1].endswith("PASS")
    assert "unknown_f1" in "\n".join(lines)  # shown, not gated
    assert "unknown_f1" not in LIMITS and "fused_class_accuracy" not in LIMITS


def test_each_limit_fails():
    for over in ({"dominant_aircraft_recall": 0.70}, {"track_f1": 0.80}, {"background_events": 3},
                 {"duplicate_events": 9}, {"noise_false_alarm_rate": 0.06}):
        ok, _, failures = check(doc(**over))
        assert not ok and len(failures) == 1, over


def test_limits_are_inclusive():
    ok, _, _ = check(doc(dominant_aircraft_recall=0.75, background_events=2, duplicate_events=8))
    assert ok


def test_missing_metric_and_wrong_seeds_fail():
    d = doc()
    del d["summary"]["track_f1"]
    assert not check(d)[0]
    assert not check({"seeds": [1], "summary": dict(GOOD)})[0]


def test_main_exit_code(tmp_path):
    import json
    p = tmp_path / "a.json"
    p.write_text(json.dumps(doc()))
    assert main([str(p)]) == 0
    p.write_text(json.dumps(doc(track_f1=0.5)))
    assert main([str(p)]) == 1
