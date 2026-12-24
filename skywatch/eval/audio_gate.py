"""Regression gate for the rendered-audio ground-truth run.

``python -m skywatch.eval.audio_e2e --out-json audio_e2e.json`` renders seeded scenarios to
WAV, extracts acoustic events from the audio and scores them against ground truth. This
gate reads that JSON and fails when a headline number crosses its limit:

    python -m skywatch.eval.audio_gate audio_e2e.json

The render is seeded, but FFT float noise across CPUs can flip a borderline event, so the
limits leave room for a few events rather than demand exact equality. unknown_f1 rests
on a handful of hidden objects, so it is shown, not gated.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

# The seeds the limits were set on (audio_e2e's defaults).
SEEDS = [101, 102, 103]

# metric -> ("min" | "max", limit). Values on 3 seeds when the gate was added (PR 27's extractor):
# dominant_aircraft_recall 0.7975, track_f1 0.8503, background_events 0, duplicate_events 4,
# noise_false_alarm_rate 0.0. track_f1's floor is that value minus 0.03.
# With the YAMNet classifier: track_f1 0.8824, noise_false_alarm_rate 0.0556 (3 of 54), fused_class_accuracy 0.8511.
# The false-alarm limit was 0.05 when the old heuristic flagged almost nothing, hidden aircraft included; 0.10
# allows 5 of 54, about the rate the feature-level benchmark accepts.
LIMITS: dict[str, tuple[str, float]] = {
    "dominant_aircraft_recall": ("min", 0.75),
    "track_f1": ("min", 0.82),
    "background_events": ("max", 2),
    "duplicate_events": ("max", 8),
    "noise_false_alarm_rate": ("max", 0.10),
    "fused_class_accuracy": ("min", 0.80),
}


def check(doc: dict[str, Any], limits: dict[str, tuple[str, float]] | None = None) -> tuple[bool, list[str], list[str]]:
    """Return (ok, table lines, failures). Pure function."""
    limits = limits or LIMITS
    summary = doc.get("summary", {})
    failures: list[str] = []
    if list(doc.get("seeds", [])) != SEEDS:
        failures.append(f"run used seeds {doc.get('seeds')}, the limits were set on {SEEDS}")
    lines = ["| metric | this run | limit | status |", "|---|---|---|---|"]
    for name, (kind, limit) in limits.items():
        v = summary.get(name)
        if not isinstance(v, (int, float)):
            failures.append(f"metric '{name}' missing from the run's summary")
            lines.append(f"| {name} | - | {kind} {limit} | MISSING |")
            continue
        bad = v < limit if kind == "min" else v > limit
        if bad:
            failures.append(f"{name} = {v} is {'below' if kind == 'min' else 'above'} its {kind} of {limit}")
        lines.append(f"| {name} | {v} | {kind} {limit} | {'FAIL' if bad else 'ok'} |")
    rest = [k for k in summary if k not in limits]
    if rest:
        lines += ["", "Not gated: " + ", ".join(f"{k} {summary[k]}" for k in rest)]
    if failures:
        lines += ["", "FAILURES:"] + [f"- {f}" for f in failures]
    lines += ["", "audio ground-truth gate: " + ("FAIL" if failures else "PASS")]
    return not failures, lines, failures


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("json", help="output of python -m skywatch.eval.audio_e2e --out-json")
    a = ap.parse_args(argv)
    ok, lines, failures = check(json.loads(Path(a.json).read_text()))
    table = "\n".join(lines)
    print(table)
    if os.environ.get("GITHUB_ACTIONS") == "true":
        for f in failures:
            print(f"::error title=audio ground-truth gate::{f}")
        summary = os.environ.get("GITHUB_STEP_SUMMARY")
        if summary:
            with open(summary, "a") as fh:
                fh.write("## Audio ground-truth gate\n\n" + table + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
