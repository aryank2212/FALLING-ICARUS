import json

from skywatch.eval import benchmark
from skywatch.eval.gate import DEFAULT_BASELINE, GATES, compare

BASE = {"seeds": [1, 2], "params": {"null_prior": 0.25},
        "metrics": {"track_f1": 0.80, "unknown_f1": 0.60, "noise_false_alarm_rate": 0.10, "fused_class_accuracy": 0.87}}


def run(**changes):
    return {**BASE["metrics"], **changes}


def test_gate_passes_identical_and_small_changes():
    assert compare(BASE, run(), [1, 2]).ok
    res = compare(BASE, run(track_f1=0.795, noise_false_alarm_rate=0.105), [1, 2])  # within tolerance
    assert res.ok and not res.regressions


def test_gate_fails_on_each_key_metric_in_its_own_direction():
    for name, (better, tol) in GATES.items():
        worse = BASE["metrics"][name] + (-2 * tol if better == "higher" else 2 * tol)
        res = compare(BASE, run(**{name: worse}), [1, 2])
        assert not res.ok and len(res.regressions) == 1 and res.regressions[0].startswith(name)
        better_val = BASE["metrics"][name] + (2 * tol if better == "higher" else -2 * tol)
        res = compare(BASE, run(**{name: better_val}), [1, 2])
        assert res.ok and res.improvements  # improvements pass, with a nudge to lock them in


def test_gate_refuses_to_pass_when_misconfigured():
    assert not compare(BASE, run(), [1, 2, 3]).ok  # different seeds from the baseline
    missing = run()
    del missing["unknown_f1"]
    res = compare(BASE, missing, [1, 2])
    assert not res.ok and "unknown_f1" in res.problems[0]
    assert compare(BASE, run(), [1, 2], params={"null_prior": 0.5}).notes  # re-tuned thresholds are noted


def test_committed_baseline_covers_the_gate():
    doc = json.loads(DEFAULT_BASELINE.read_text())
    assert doc["seeds"] == benchmark.QUICK_SEEDS
    assert all(isinstance(doc["metrics"][k], (int, float)) for k in GATES)
    assert doc["params"] == json.loads((DEFAULT_BASELINE.parents[2] / "eval_results.json").read_text())["best_params"]


def test_quick_cli_is_deterministic_and_gates(tmp_path, capsys):
    """End to end on one seed: write a baseline, the same code passes against it, and a
    baseline that is better than the code fails the run (exit 1)."""
    base = tmp_path / "baseline.json"
    assert benchmark.main(["--quick", "--seeds", "101", "--baseline", str(base), "--write-baseline"]) == 0
    assert benchmark.main(["--quick", "--seeds", "101", "--baseline", str(base), "--out-json", str(tmp_path / "q.json")]) == 0
    first = json.loads(base.read_text())["metrics"]
    assert json.loads((tmp_path / "q.json").read_text())["metrics"] == first  # identical numbers on a rerun
    doc = json.loads(base.read_text())
    doc["metrics"]["track_f1"] = round(first["track_f1"] + 0.05, 4)
    base.write_text(json.dumps(doc))
    assert benchmark.main(["--quick", "--seeds", "101", "--baseline", str(base)]) == 1
    assert "REGRESSED" in capsys.readouterr().out
