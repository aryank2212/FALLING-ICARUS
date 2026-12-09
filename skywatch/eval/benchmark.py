"""Benchmark: tune on dev seeds, report on held-out test seeds.

    python -m skywatch.eval.benchmark            # writes docs/evaluation.md + eval_results.json

Protocol
* Decision thresholds (null_prior, unknown_threshold, noise_threshold) are
  grid-searched on DEV seeds only. TEST seeds are never seen during tuning.
* Ablation: the same test set with sound-delay correction disabled.
* Latency: fusion per event, and event -> finished report with the offline
  scripted brain (an LLM brain adds network/model time on top; measured separately).
"""

from __future__ import annotations

import argparse
import itertools
import json
import statistics
import time
from pathlib import Path
from typing import Any

from ..fusion.matcher import FusionParams
from ..pipeline import redecide, run_fusion
from ..sim.synthetic import generate
from .metrics import evaluate, merge

DEV_SEEDS = [1, 2, 3, 4, 5]
TEST_SEEDS = [101, 102, 103, 104, 105, 106, 107, 108, 109, 110]
GRID = {
    "null_prior": [0.05, 0.1, 0.25, 0.5, 1.0, 2.0],
    "unknown_threshold": [0.4, 0.5, 0.6, 0.7],
    "noise_threshold": [0.35, 0.45, 0.55],
}


def objective(m: dict[str, Any]) -> float:
    """Balance identification (track F1) and triage (unknown F1), and punish
    false alarms on noise, which are what wears out a human analyst."""
    return 0.4 * m["track_matching"]["f1"] + 0.4 * m["unknown_flag"]["f1"] - 0.2 * m["false_alarm_rate_noise"]


def tune(seeds: list[int]) -> tuple[FusionParams, list[dict[str, Any]]]:
    scenarios = [generate(seed=s) for s in seeds]
    base = FusionParams()
    outs = [run_fusion(sc.stations, sc.tracks, sc.events, base) for sc in scenarios]
    table = []
    for combo in itertools.product(*GRID.values()):
        p = FusionParams.from_dict(dict(zip(GRID.keys(), combo)))
        evals = [evaluate(sc.events, redecide(o.scored, p)) for sc, o in zip(scenarios, outs)]
        m = merge(evals)
        table.append({"params": dict(zip(GRID.keys(), combo)), "objective": round(objective(m), 4),
                      "track_f1": m["track_matching"]["f1"], "unknown_f1": m["unknown_flag"]["f1"],
                      "noise_far": m["false_alarm_rate_noise"]})
    table.sort(key=lambda r: -r["objective"])
    return FusionParams(**table[0]["params"]), table


def run_test(seeds: list[int], p: FusionParams, with_agent: bool = True) -> dict[str, Any]:
    evals, calib_err, gnss_hits, fusion_lat, report_lat, n_incidents, chains_multi = [], [], 0, [], [], 0, 0
    for s in seeds:
        sc = generate(seed=s)
        out = run_fusion(sc.stations, sc.tracks, sc.events, p)
        # final decisions use tuned thresholds (run_fusion already did)
        evals.append(evaluate(sc.events, out.results))
        fusion_lat.append(out.latency_ms["per_event_mean"])
        for node, c in out.calibration.items():
            calib_err.append(abs(c.clock_offset_s - sc.true_clock_offsets[node]))
        spoofed = sc.tracks[0].icao24
        gnss_hits += any(g.icao24 == spoofed and g.plausibility < 0.8 for g in out.gnss)
        n_incidents += len(out.incidents)
        chains_multi += sum(len(c.stations) > 1 for c in out.chains)
        if with_agent and out.incidents:
            from ..agent.brain import ScriptedBrain
            from ..agent.investigator import investigate_incident
            for inc in out.incidents[:3]:
                t = time.perf_counter()
                investigate_incident(inc, out, sc, brain=ScriptedBrain())
                report_lat.append((time.perf_counter() - t) * 1000)
    m = merge(evals)
    m["fusion_latency_ms_per_event_mean"] = round(statistics.mean(fusion_lat), 2)
    if report_lat:
        m["report_latency_ms_scripted"] = {"mean": round(statistics.mean(report_lat), 1), "max": round(max(report_lat), 1), "n": len(report_lat)}
    m["calibration"] = {"nodes_calibrated": len(calib_err),
                        "mean_abs_error_s": round(statistics.mean(calib_err), 3) if calib_err else None}
    m["gnss_spoof_detected"] = f"{gnss_hits}/{len(seeds)}"
    m["incidents"] = n_incidents
    m["multi_station_chains"] = chains_multi
    return m


def _fmt_cls(c: dict[str, Any]) -> str:
    rows = ["| class | precision | recall | F1 | support |", "|---|---|---|---|---|"]
    for k, v in c.items():
        if k.startswith("_"):
            continue
        rows.append(f"| {k} | {v['precision']:.3f} | {v['recall']:.3f} | {v['f1']:.3f} | {v['tp'] + v['fn']} |")
    rows.append(f"\nAccuracy: **{c['_accuracy']['value']:.3f}** over {c['_accuracy']['n']} aircraft events.")
    return "\n".join(rows)


def _class_commentary(test: dict[str, Any]) -> str:
    a = test["class_acoustic"]["_accuracy"]["value"]
    f = test["class_fused"]["_accuracy"]["value"]
    verdict = (f"Fusion raised class accuracy from {a:.3f} to {f:.3f}: a matched ADS-B emitter category is "
               "better evidence than a distant, blurry sound." if f > a + 0.005 else
               f"Fusion did not improve class accuracy ({a:.3f} -> {f:.3f}). Wrong-track matches and aircraft "
               "that broadcast no emitter category cancel out the benefit in this run.")
    return ("The acoustic \"classifier\" in simulation is a confusion model whose accuracy falls with range "
            "(it stands in for PANNs/AST, which have not yet been measured on real recordings here). " + verdict +
            " Drones never match (they carry no ADS-B), so their class always comes from acoustics alone.")


def write_markdown(path: Path, best: FusionParams, table: list[dict[str, Any]], test: dict[str, Any],
                   ablation: dict[str, Any], default: dict[str, Any]) -> None:
    tm, uf = test["track_matching"], test["unknown_flag"]
    md = f"""# Evaluation report

Generated by `python -m skywatch.eval.benchmark`. All numbers below come from the
**synthetic** scenario generator (`skywatch/sim/synthetic.py`), not from real recordings.
They measure the fusion logic under a known model of the world. See
[limitations.md](limitations.md) for why that matters, and "Real-data protocol" below
for how to produce the numbers that count.

## Protocol

* Dev seeds {DEV_SEEDS} are used to grid-search decision thresholds ({len(table)} combinations).
* Test seeds {TEST_SEEDS} are held out, never used during tuning.
* Each scenario: 1 h, 3 stations, ~45 ADS-B aircraft, 6 drones and 2 transponder-off helicopters
  with no ADS-B, 40 non-aircraft noise events (20% deliberately aircraft-like), unknown node
  clock offsets of up to ±4 s, one spoofed ADS-B track, and one GNSS jamming cluster.
* The generator's audibility, timing noise and speed of sound differ on purpose from the matcher's assumptions.

Selected thresholds: `null_prior={best.null_prior}`, `unknown_threshold={best.unknown_threshold}`,
`noise_threshold={best.noise_threshold}`.

## Held-out results ({test['runs']} scenarios, {test['n_events']} events)

| metric | value |
|---|---|
| Track matching precision | **{tm['precision']:.3f}** |
| Track matching recall | **{tm['recall']:.3f}** |
| Unknown-event flag precision | **{uf['precision']:.3f}** |
| Unknown-event flag recall | **{uf['recall']:.3f}** |
| Hidden objects (drones / dark helicopters) with at least one flagged event | {test['hidden_objects']['flagged']}/{test['hidden_objects']['heard']} ({test['hidden_objects']['recall']:.3f}) |
| False-alarm rate on noise (bird/wind/road flagged unknown) | **{test['false_alarm_rate_noise']:.3f}** |
| ADS-B aircraft wrongly flagged unknown | {test['adsb_flagged_unknown_rate']:.3f} |
| Spoofed ADS-B track flagged by GNSS monitor | {test['gnss_spoof_detected']} |
| Nodes self-calibrated / mean abs clock error | {test['calibration']['nodes_calibrated']} / {test['calibration']['mean_abs_error_s']} s |
| Multi-station chains | {test['multi_station_chains']} |
| Fusion latency, mean per event | {test['fusion_latency_ms_per_event_mean']} ms |
| Event to finished report (scripted brain) | {test.get('report_latency_ms_scripted', {}).get('mean', 'n/a')} ms mean, {test.get('report_latency_ms_scripted', {}).get('max', 'n/a')} ms max |

Outcome counts (truth -> decision): `{json.dumps(test['counts'])}`

### Aircraft class: acoustic classifier alone

{_fmt_cls(test['class_acoustic'])}

### Aircraft class: after fusion with ADS-B

{_fmt_cls(test['class_fused'])}

{_class_commentary(test)}

## Ablation: sound-delay correction off (same test set)

| metric | with correction | without |
|---|---|---|
| Track matching F1 | {tm['f1']:.3f} | {ablation['track_matching']['f1']:.3f} |
| Unknown flag F1 | {uf['f1']:.3f} | {ablation['unknown_flag']['f1']:.3f} |
| ADS-B wrongly flagged unknown | {test['adsb_flagged_unknown_rate']:.3f} | {ablation['adsb_flagged_unknown_rate']:.3f} |

## Untuned defaults (same test set)

| metric | tuned | defaults |
|---|---|---|
| Track matching F1 | {tm['f1']:.3f} | {default['track_matching']['f1']:.3f} |
| Unknown flag F1 | {uf['f1']:.3f} | {default['unknown_flag']['f1']:.3f} |
| Noise false-alarm rate | {test['false_alarm_rate_noise']:.3f} | {default['false_alarm_rate_noise']:.3f} |

## Top 5 threshold settings on dev

| null_prior | unknown_thr | noise_thr | objective | track F1 | unknown F1 | noise FAR |
|---|---|---|---|---|---|---|
""" + "\n".join(f"| {r['params']['null_prior']} | {r['params']['unknown_threshold']} | {r['params']['noise_threshold']} | {r['objective']} | {r['track_f1']} | {r['unknown_f1']} | {r['noise_far']} |" for r in table[:5]) + """

## Real-data protocol (what to run next)

1. Record ADS-B around your station: `skywatch record-adsb --lat .. --lon .. --minutes 60 --out data/runtime/adsb.jsonl`
2. At the same time record audio on a phone (or the `/node` page, which timestamps against the server clock).
3. Extract events: `skywatch extract-audio rec.wav --node phone-1 --lat .. --lon .. --t0 <unix start>`
4. Hand-label events in the generated JSONL (`truth` field: `adsb:<icao>`, `unknown:<class>`, `noise:<kind>`), using
   the ADS-B log and your own notes. Keep a held-out day that you never tune on.
5. `skywatch eval-real --adsb .. --events ..` prints the same metrics as above.
"""
    path.write_text(md)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-md", default="docs/evaluation.md")
    ap.add_argument("--out-json", default="eval_results.json")
    ap.add_argument("--no-agent", action="store_true")
    a = ap.parse_args(argv)
    t = time.time()
    best, table = tune(DEV_SEEDS)
    print(f"tuned on dev in {time.time() - t:.1f}s -> {best.null_prior=} {best.unknown_threshold=} {best.noise_threshold=}")
    test = run_test(TEST_SEEDS, best, with_agent=not a.no_agent)
    abl_p = FusionParams(**{**{k: getattr(best, k) for k in GRID}, "sound_delay_correction": False})
    ablation = run_test(TEST_SEEDS, abl_p, with_agent=False)
    default = run_test(TEST_SEEDS, FusionParams(), with_agent=False)
    Path(a.out_md).parent.mkdir(parents=True, exist_ok=True)
    write_markdown(Path(a.out_md), best, table, test, ablation, default)
    Path(a.out_json).write_text(json.dumps({"best_params": {k: getattr(best, k) for k in GRID}, "test": test,
                                            "ablation_no_sound_delay": ablation, "defaults": default,
                                            "dev_grid_top10": table[:10]}, indent=2))
    print(f"track F1 {test['track_matching']['f1']}  unknown F1 {test['unknown_flag']['f1']}  "
          f"noise FAR {test['false_alarm_rate_noise']}  | ablation track F1 {ablation['track_matching']['f1']}")
    print(f"wrote {a.out_md} and {a.out_json} in {time.time() - t:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
