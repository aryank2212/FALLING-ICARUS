"""Benchmark regression gate.

``python -m skywatch.eval.benchmark --quick`` re-runs the held-out test seeds with the
shipped decision thresholds (``best_params`` in eval_results.json). It does no tuning and
runs no agent, and the scenarios are seeded, so the numbers are deterministic. It then
compares them with the committed baseline (``skywatch/eval/baseline.json``) and fails when
a key metric is worse than the baseline by more than its tolerance.

The baseline only changes on purpose: ``--quick --write-baseline`` rewrites it, and a PR
that changes it must say why in its description. CI flags such PRs.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_BASELINE = Path(__file__).with_name("baseline.json")

# metric -> (better direction, allowed regression). One event changes track F1 by ~0.001,
# unknown-flag F1 by ~0.005, the noise false-alarm rate by ~0.0025 and fused class accuracy
# by ~0.001 on the 10 held-out seeds, so these tolerances absorb a few events, not a trend.
GATES: dict[str, tuple[str, float]] = {
    "track_f1": ("higher", 0.01),
    "unknown_f1": ("higher", 0.015),
    "noise_false_alarm_rate": ("lower", 0.01),
    "fused_class_accuracy": ("higher", 0.01),
}


def summarize(m: dict[str, Any]) -> dict[str, Any]:
    """Flatten a run_test() result into the deterministic numbers the gate tracks.
    Latency is left out on purpose: it depends on the machine, not on the code."""
    tm, uf, c = m["track_matching"], m["unknown_flag"], m["counts"]
    # A false track match is either an ADS-B event given the wrong aircraft, or a noise or
    # hidden-object event given any aircraft. The second kind are separate counts.
    wrong_track = tm["fp"] - c.get("noise->matched", 0) - c.get("unknown->matched", 0)
    return {
        "n_events": m["n_events"],
        "track_f1": tm["f1"], "track_precision": tm["precision"], "track_recall": tm["recall"],
        "wrong_track_matches": wrong_track,
        "unknown_f1": uf["f1"], "unknown_precision": uf["precision"], "unknown_recall": uf["recall"],
        "hidden_matched_to_adsb": c.get("unknown->matched", 0),
        "hidden_objects_flagged": f"{m['hidden_objects']['flagged']}/{m['hidden_objects']['heard']}",
        "noise_false_alarm_rate": m["false_alarm_rate_noise"],
        "adsb_flagged_unknown_rate": m["adsb_flagged_unknown_rate"],
        "acoustic_class_accuracy": m["class_acoustic"]["_accuracy"]["value"],
        "fused_class_accuracy": m["class_fused"]["_accuracy"]["value"],
        "calibration_nodes": m["calibration"]["nodes_calibrated"],
        "calibration_mean_abs_error_s": m["calibration"]["mean_abs_error_s"],
        "multi_station_chains": m["multi_station_chains"],
        "incidents": m["incidents"],
        "gnss_spoof_detected": m["gnss_spoof_detected"],
        "counts": dict(sorted(c.items())),
    }


@dataclass
class GateResult:
    ok: bool
    rows: list[dict[str, Any]] = field(default_factory=list)
    regressions: list[str] = field(default_factory=list)
    improvements: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)   # the gate itself cannot run as configured
    notes: list[str] = field(default_factory=list)


def compare(baseline: dict[str, Any], current: dict[str, Any], seeds: list[int],
            params: dict[str, Any] | None = None, gates: dict[str, tuple[str, float]] | None = None) -> GateResult:
    """Compare a quick run with the baseline document. Pure function (no I/O)."""
    gates = gates or GATES
    res = GateResult(ok=True)
    if list(baseline.get("seeds", [])) != list(seeds):
        res.problems.append(f"baseline was written for seeds {baseline.get('seeds')}, this run used {seeds}: "
                            "rewrite it with --quick --write-baseline")
    if params is not None and baseline.get("params") not in (None, params):
        res.notes.append(f"thresholds differ from the baseline's ({baseline.get('params')} -> {params}); "
                         "if eval_results.json was re-tuned on purpose, rewrite the baseline")
    base = baseline.get("metrics", {})
    for name, (better, tol) in gates.items():
        if not isinstance(base.get(name), (int, float)) or not isinstance(current.get(name), (int, float)):
            res.problems.append(f"metric '{name}' missing from the baseline or from this run")
            continue
        b, c = float(base[name]), float(current[name])
        delta = c - b
        worse = -delta if better == "higher" else delta  # > 0 means worse
        status = "ok"
        if worse > tol + 1e-9:
            status = "REGRESSED"
            res.regressions.append(f"{name}: {b:.4f} -> {c:.4f} ({delta:+.4f}; {better} is better, tolerance {tol})")
        elif -worse > tol + 1e-9:
            status = "improved"
            res.improvements.append(f"{name}: {b:.4f} -> {c:.4f} ({delta:+.4f})")
        res.rows.append({"metric": name, "baseline": b, "current": c, "delta": round(delta, 4),
                         "better": better, "tolerance": tol, "status": status})
    res.ok = not res.regressions and not res.problems
    return res


def format_result(res: GateResult, current: dict[str, Any], baseline: dict[str, Any],
                  gates: dict[str, tuple[str, float]] | None = None) -> str:
    gates = gates or GATES
    lines = ["| metric | baseline | this run | delta | tolerance | status |", "|---|---|---|---|---|---|"]
    for r in res.rows:
        lines.append(f"| {r['metric']} ({r['better']} is better) | {r['baseline']:.4f} | {r['current']:.4f} | "
                     f"{r['delta']:+.4f} | {r['tolerance']} | {r['status']} |")
    info = [k for k in current if k not in gates and k != "counts"]
    base = baseline.get("metrics", {})
    lines += ["", "Not gated (for reference):", "", "| metric | baseline | this run |", "|---|---|---|"]
    lines += [f"| {k} | {base.get(k, '-')} | {current[k]} |" for k in info]
    if res.problems:
        lines += ["", "GATE MISCONFIGURED:"] + [f"- {p}" for p in res.problems]
    if res.regressions:
        lines += ["", "REGRESSIONS (beyond tolerance):"] + [f"- {r}" for r in res.regressions]
    if res.improvements:
        lines += ["", "Improved beyond tolerance. Lock the gain in: rerun with --write-baseline (fusion benchmark: --quick --write-baseline) and "
                  "justify the new baseline in the PR:"] + [f"- {r}" for r in res.improvements]
    lines += [f"- note: {n}" for n in res.notes]
    lines += ["", "benchmark gate: " + ("PASS" if res.ok else "FAIL")]
    return "\n".join(lines)


def load_baseline(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text())


def write_baseline(path: str | Path, current: dict[str, Any], seeds: list[int], params: dict[str, Any]) -> None:
    doc = {
        "about": "Benchmark regression gate baseline. Written by `python -m skywatch.eval.benchmark --quick "
                 "--write-baseline`. A PR that changes this file must justify the new numbers in its description.",
        "seeds": list(seeds),
        "params": params,
        "gates": {k: {"better": b, "tolerance": t} for k, (b, t) in GATES.items()},
        "metrics": current,
    }
    Path(path).write_text(json.dumps(doc, indent=2) + "\n")


def github_annotations(res: GateResult, table: str) -> None:
    """In GitHub Actions: error annotations for regressions and the table in the job summary."""
    if os.environ.get("GITHUB_ACTIONS") != "true":
        return
    for msg in res.problems + res.regressions:
        print(f"::error title=benchmark gate::{msg}")
    for msg in res.improvements:
        print(f"::notice title=benchmark improved::{msg} (update the baseline to lock it in)")
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a") as f:
            f.write("## Benchmark regression gate\n\n" + table + "\n")
