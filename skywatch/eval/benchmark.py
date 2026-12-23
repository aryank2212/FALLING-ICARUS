"""Benchmark: tune on dev seeds, report on held-out test seeds.

    python -m skywatch.eval.benchmark            # writes docs/evaluation.md + eval_results.json
    python -m skywatch.eval.benchmark --quick    # regression gate against skywatch/eval/baseline.json

Protocol
* Decision thresholds (see GRID) are grid-searched on DEV seeds only. TEST seeds are never seen during tuning.
* Ablation: the same test set with sound-delay correction disabled.
* Latency: fusion per event, and event -> finished report with the offline
  scripted brain (an LLM brain adds network/model time on top; measured separately).
* Quick mode (CI gate): the test seeds with the shipped thresholds from
  eval_results.json, no tuning, no agent. Deterministic; see eval/gate.py.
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
from .robustness import INDEPENDENT, pool_map, score_grid, study
from .robustness import markdown as robustness_markdown

DEV_SEEDS = list(range(1, 21))
TEST_SEEDS = [101, 102, 103, 104, 105, 106, 107, 108, 109, 110]
# The regression gate uses the whole held-out set: about 25 s locally, and with the shipped
# thresholds it reproduces the headline test numbers exactly, so the gate guards those numbers.
QUICK_SEEDS = TEST_SEEDS
GRID = {
    "null_prior": [0.1, 0.25, 0.4],
    "noise_prior": [0.35, 0.5, 0.75],
    "unknown_threshold": [0.4, 0.5, 0.6, 0.7],
    "noise_posterior": [0.35, 0.4, 0.45, 0.5, 0.55, 0.6],
}
# Skies in which a setting must not flag fewer hidden objects, or raise more noise false alarms, than
# the older one-event-at-a-time matcher (robustness.INDEPENDENT). Best objective among those wins, so
# quieter output is never bought by missing drones.
GUARD_SKIES = ("standard", "quiet")


def objective(m: dict[str, Any]) -> float:
    """Balance identification (track F1) and triage (unknown F1), and punish
    false alarms on noise, which are what wears out a human analyst."""
    return 0.4 * m["track_matching"]["f1"] + 0.4 * m["unknown_flag"]["f1"] - 0.2 * m["false_alarm_rate_noise"]


def tune(seeds: list[int]) -> tuple[FusionParams, list[dict[str, Any]]]:
    combos = [dict(zip(GRID.keys(), c)) for c in itertools.product(*GRID.values())]
    settings = [INDEPENDENT, *combos]
    runs = pool_map(score_grid, [(k, s, settings) for k in GUARD_SKIES for s in seeds])
    merged = {k: [merge([evals[i] for evals in runs[n * len(seeds):(n + 1) * len(seeds)]]) for i in range(len(settings))]
              for n, k in enumerate(GUARD_SKIES)}
    table = []
    for i, combo in enumerate(combos, start=1):
        m = merged["standard"][i]
        ok = all(sky[i]["hidden_objects"]["recall"] >= sky[0]["hidden_objects"]["recall"]
                 and sky[i]["false_alarm_rate_noise"] <= sky[0]["false_alarm_rate_noise"] for sky in merged.values())
        table.append({"params": combo, "objective": round(objective(m), 4),
                      "track_f1": m["track_matching"]["f1"], "unknown_f1": m["unknown_flag"]["f1"],
                      "noise_far": m["false_alarm_rate_noise"], "hidden_recall": m["hidden_objects"]["recall"],
                      "no_worse_than_old": ok})
    table.sort(key=lambda r: (not r["no_worse_than_old"], -r["objective"]))
    return FusionParams(**table[0]["params"]), table


def _scored(job: tuple[int, dict[str, Any]]) -> tuple[Any, Any, FusionParams]:
    seed, params = job
    sc = generate(seed=seed)
    o = run_fusion(sc.stations, sc.tracks, sc.events, FusionParams.from_dict(params), weather=sc.context.get("weather"))
    return sc.events, o.scored, o.params


def calibrate(p: FusionParams) -> dict[str, Any]:
    """Fit the temperature on dev seeds, then score calibration on the held-out seeds."""
    from .calibration import fit_temperature, summary
    dev = pool_map(_scored, [(s, p.to_dict()) for s in DEV_SEEDS])
    t, curve = fit_temperature([scored for _, scored, _ in dev], dev[0][2])
    test = pool_map(_scored, [(s, {**p.to_dict(), "temperature": t}) for s in TEST_SEEDS])
    nll = dict(curve)
    return {"temperature": t, "nll_at_1": nll.get(1.0, float("nan")), "nll_at_best": nll[t], "curve": curve,
            "test": summary((events, redecide(scored, q)) for events, scored, q in test)}


def _test_seed(job: tuple[int, dict[str, Any], bool, bool]) -> dict[str, Any]:
    s, params, with_agent, use_weather = job
    sc = generate(seed=s)
    out = run_fusion(sc.stations, sc.tracks, sc.events, FusionParams.from_dict(params),
                     weather=sc.context.get("weather") if use_weather else None)
    spoofed = sc.tracks[0].icao24
    report_lat = []
    if with_agent and out.incidents:
        from ..agent.brain import ScriptedBrain
        from ..agent.investigator import investigate_incident
        for inc in out.incidents[:3]:
            t = time.perf_counter()
            investigate_incident(inc, out, sc, brain=ScriptedBrain())
            report_lat.append((time.perf_counter() - t) * 1000)
    return {"eval": evaluate(sc.events, out.results), "fusion_lat": out.latency_ms["per_event_mean"],
            "calib_err": [abs(c.clock_offset_s - sc.true_clock_offsets[node]) for node, c in out.calibration.items()],
            "gnss_hit": any(g.icao24 == spoofed and g.plausibility < 0.8 for g in out.gnss),
            "report_lat": report_lat, "incidents": len(out.incidents),
            "chains_multi": sum(len(c.stations) > 1 for c in out.chains)}


def run_test(seeds: list[int], p: FusionParams, with_agent: bool = True, use_weather: bool = True) -> dict[str, Any]:
    jobs = [(s, p.to_dict(), with_agent, use_weather) for s in seeds]
    # one process when latencies are reported, so that seeds do not compete for the CPU
    runs = [_test_seed(j) for j in jobs] if with_agent or len(jobs) == 1 else pool_map(_test_seed, jobs)
    m = merge([r["eval"] for r in runs])
    calib_err = [e for r in runs for e in r["calib_err"]]
    report_lat = [x for r in runs for x in r["report_lat"]]
    m["fusion_latency_ms_per_event_mean"] = round(statistics.mean(r["fusion_lat"] for r in runs), 2)
    if report_lat:
        m["report_latency_ms_scripted"] = {"mean": round(statistics.mean(report_lat), 1), "max": round(max(report_lat), 1), "n": len(report_lat)}
    m["calibration"] = {"nodes_calibrated": len(calib_err),
                        "mean_abs_error_s": round(statistics.mean(calib_err), 3) if calib_err else None}
    m["gnss_spoof_detected"] = f"{sum(r['gnss_hit'] for r in runs)}/{len(seeds)}"
    m["incidents"] = sum(r["incidents"] for r in runs)
    m["multi_station_chains"] = sum(r["chains_multi"] for r in runs)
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


def gate_section() -> str:
    """The evaluation report's description of the CI regression gate (built from the gate's own settings)."""
    from .gate import GATES
    names = {"track_f1": "Track matching F1", "unknown_f1": "Unknown flag F1",
             "noise_false_alarm_rate": "Noise false-alarm rate", "fused_class_accuracy": "Fused class accuracy"}
    rows = "\n".join(f"| {names.get(k, k)} | {'drops' if b == 'higher' else 'rises'} by more than {t} |" for k, (b, t) in GATES.items())
    return f"""## Regression gate (CI)

`python -m skywatch.eval.benchmark --quick` re-runs the {len(QUICK_SEEDS)} held-out test seeds with the shipped
thresholds (`best_params` in eval_results.json). It does no tuning and runs no agent, so its numbers are
deterministic and equal the held-out results above (latency aside). The `benchmark-gate` CI job compares
them with the committed baseline, `skywatch/eval/baseline.json`, and fails when a gated metric gets worse:

| gated metric | the gate fails if it |
|---|---|
{rows}

To change the baseline on purpose, run `python -m skywatch.eval.benchmark --quick --write-baseline` and
justify the new numbers in the PR description. CI flags every PR that changes the file."""


def weather_section(test: dict[str, Any], no_weather: dict[str, Any] | None) -> str:
    if not no_weather:
        return ""
    tm, uf = test["track_matching"], test["unknown_flag"]
    return f"""
## Ablation: weather-blind sound speed (same test set)

Each synthetic seed has its own temperature (2 to 24 C) and surface wind (1 to 12 m/s), and the truth
propagates sound with them. Weather-blind matching assumes 15 C in still air.

| metric | with weather | weather-blind |
|---|---|---|
| Track matching F1 | {tm['f1']:.4f} | {no_weather['track_matching']['f1']:.4f} |
| Unknown flag F1 | {uf['f1']:.4f} | {no_weather['unknown_flag']['f1']:.4f} |

The two are within noise of each other: loudness-peak picking (seconds) dominates the timing error, not the
sound-speed error (well under a second at 10 km), which grows with range and wind speed.
"""


def calibration_section(cal: dict[str, Any] | None) -> str:
    if not cal:
        return ""
    def table(bins: list[dict[str, Any]]) -> str:
        rows = "\n".join(f"| {b['lo']:.1f}-{b['hi']:.1f} | {b['n']} | {b['mean_pred']:.2f} | {b['frac_true']:.2f} |" for b in bins)
        return "| predicted | n | mean predicted | observed |\n|---|---|---|---|\n" + rows
    m, u = cal["test"]["match"], cal["test"]["unknown"]
    return f"""
## Posterior calibration (held-out test set)

Is "p = 0.8" right 80% of the time? Temperature T divides every log-likelihood before the
posterior is normalised. It is fit on dev seeds by minimising the negative log posterior of the true
hypothesis: **T = {cal['temperature']}** (dev NLL {cal['nll_at_1']:.3f} at T = 1, {cal['nll_at_best']:.3f} at the best T).
T = 1 means the likelihood model is already calibrated on this generator and nothing is rescaled.

| question | n | ECE | Brier |
|---|---|---|---|
| best candidate is the true aircraft | {m['n']} | {m['ece']:.3f} | {m['brier']:.3f} |
| p(unknown) vs. truly no ADS-B | {u['n']} | {u['ece']:.3f} | {u['brier']:.3f} |

### Reliability: best-candidate posterior

{table(m['bins'])}

### Reliability: p(unknown)

{table(u['bins'])}

Calibration on synthetic data says the likelihood terms match the generator, not the world. Re-fit T on
labelled real recordings (`skywatch calibration --session DIR`) before trusting real-world posteriors.
"""


def doppler_section(test: dict[str, Any], dop: dict[str, Any] | None) -> str:
    if not dop:
        return ""
    tm, uf = test["track_matching"], test["unknown_flag"]
    return f"""
## Variant: Doppler-shift cue (same test set, same thresholds)

When an event carries a measured pitch ratio (dominant tone before vs. after the peak; about 30% of
synthetic events, more at high SNR, also passing cars), `use_doppler=True` adds a likelihood term
comparing it with the ratio each candidate track's geometry predicts (`fusion/doppler.py`). Unknown
events with a ratio also get a lower bound on source speed. **Off by default**; toggle it in Replay.

| metric | default | with Doppler |
|---|---|---|
| Track matching precision | {tm['precision']:.3f} | {dop['track_matching']['precision']:.3f} |
| Track matching F1 | {tm['f1']:.3f} | {dop['track_matching']['f1']:.3f} |
| Unknown flag F1 | {uf['f1']:.3f} | {dop['unknown_flag']['f1']:.3f} |
| Noise false-alarm rate | {test['false_alarm_rate_noise']:.3f} | {dop['false_alarm_rate_noise']:.3f} |
| Objective | {objective(test):.4f} | {objective(dop):.4f} |

Distant aircraft of any kind have a ratio close to 1, so the ratio rarely tells two candidates apart, and
an unidentified slow source looks like a distant airliner. It does not earn a place in the default.
"""


def write_markdown(path: Path, best: FusionParams, table: list[dict[str, Any]], test: dict[str, Any],
                   ablation: dict[str, Any], no_weather: dict[str, Any] | None = None,
                   robust: str = "", cal: dict[str, Any] | None = None, dop: dict[str, Any] | None = None) -> None:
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

Selected thresholds: {", ".join(f"`{k}={getattr(best, k)}`" for k in GRID)}. The best dev
objective wins among settings that, in both the {" and the ".join(GUARD_SKIES)} dev skies, flag at least as many
hidden objects and raise no more noise false alarms than the older one-event-at-a-time matcher. A stricter
noise setting (`noise_prior=0.5`, `noise_posterior=0.45`) cuts noise false alarms on the dev seeds from about 8%
to 3%, but flags 79% of hidden objects instead of 87%.

One more limit is fixed rather than searched: an aircraft is only named when p(noise) is below
`match_noise_limit={best.match_noise_limit}`. The simulator barely prefers a value, but on audio rendered from dev seeds 1 to 8
(`skywatch.eval.audio_e2e`) track F1 is 0.858 without it, 0.890 with it and 0.886 with the older matcher.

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
{robust}{weather_section(test, no_weather)}{doppler_section(test, dop)}{calibration_section(cal)}
## Top 5 threshold settings on dev (that pass the no-worse rule)

| null_prior | noise_prior | unknown_thr | noise_post | objective | track F1 | unknown F1 | noise FAR | hidden objects |
|---|---|---|---|---|---|---|---|---|
""" + "\n".join(f"| {' | '.join(str(v) for v in r['params'].values())} | {r['objective']} | {r['track_f1']} | {r['unknown_f1']} | {r['noise_far']} | {r['hidden_recall']} |" for r in table[:5]) + "\n\n" + gate_section() + """

## Real-data protocol (what to run next)

1. Record ADS-B around your station: `skywatch record-adsb --lat .. --lon .. --minutes 60 --out data/runtime/adsb.jsonl`
2. At the same time record audio on a phone (or the `/node` page, which timestamps against the server clock).
3. Extract events: `skywatch extract-audio rec.wav --node phone-1 --lat .. --lon .. --t0 <unix start>`
4. Hand-label events in the generated JSONL (`truth` field: `adsb:<icao>`, `unknown:<class>`, `noise:<kind>`), using
   the ADS-B log and your own notes. Keep a held-out day that you never tune on.
5. `skywatch eval-real --adsb .. --events ..` prints the same metrics as above.
"""
    path.write_text(md)


def shipped_params(path: str | None = None) -> tuple[FusionParams, dict[str, Any], Path]:
    """Thresholds the project ships (eval_results.json best_params), as the gate must test them."""
    cands = [Path(path)] if path else [Path("eval_results.json"), Path(__file__).resolve().parents[2] / "eval_results.json"]
    for p in cands:
        if p.is_file():
            best = json.loads(p.read_text())["best_params"]
            return FusionParams(**best), best, p
    raise FileNotFoundError(f"no eval_results.json with best_params at {', '.join(map(str, cands))}")


def run_quick(a: argparse.Namespace) -> int:
    from .gate import DEFAULT_BASELINE, compare, format_result, github_annotations, load_baseline, summarize, write_baseline
    t = time.time()
    seeds = [int(s) for s in a.seeds.split(",")] if a.seeds else QUICK_SEEDS
    params, best, src = shipped_params(a.params)
    current = summarize(run_test(seeds, params, with_agent=False))
    print(f"quick benchmark: seeds {seeds}, thresholds {best} from {src}, {time.time() - t:.1f}s")
    if a.out_json:
        Path(a.out_json).write_text(json.dumps({"seeds": seeds, "params": best, "metrics": current}, indent=2) + "\n")
    baseline_path = Path(a.baseline) if a.baseline else DEFAULT_BASELINE
    if a.write_baseline:
        if baseline_path.is_file():  # show what changes, for the PR description
            old = load_baseline(baseline_path)
            print("previous baseline -> this run:\n" + format_result(compare(old, current, seeds, best), current, old))
        else:
            print(json.dumps(current, indent=2))
        write_baseline(baseline_path, current, seeds, best)
        print(f"wrote baseline {baseline_path}. Say why in the PR description.")
        return 0
    if not baseline_path.is_file():
        print(f"no baseline at {baseline_path}: create one with --quick --write-baseline")
        return 1
    baseline = load_baseline(baseline_path)
    res = compare(baseline, current, seeds, best)
    table = format_result(res, current, baseline)
    print(table)
    github_annotations(res, table)
    return 0 if res.ok else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-md", default="docs/evaluation.md")
    ap.add_argument("--out-json", default=None, help="results JSON (default: eval_results.json; --quick writes one only if given)")
    ap.add_argument("--no-agent", action="store_true")
    ap.add_argument("--quick", action="store_true",
                    help="regression gate: held-out seeds, shipped thresholds, no tuning, no agent; compare with the baseline")
    ap.add_argument("--params", help="with --quick: eval_results.json to take best_params from (default: ./eval_results.json)")
    ap.add_argument("--baseline", help="with --quick: baseline JSON (default: skywatch/eval/baseline.json)")
    ap.add_argument("--write-baseline", action="store_true",
                    help="with --quick: overwrite the baseline with this run instead of checking (justify it in the PR)")
    ap.add_argument("--seeds", help="with --quick: comma-separated seeds (default: the held-out test seeds)")
    a = ap.parse_args(argv)
    if a.quick:
        return run_quick(a)
    if a.write_baseline or a.baseline or a.seeds or a.params:
        ap.error("--write-baseline, --baseline, --seeds and --params need --quick")
    a.out_json = a.out_json or "eval_results.json"
    t = time.time()
    best, table = tune(DEV_SEEDS)
    print(f"tuned on dev in {time.time() - t:.1f}s -> {table[0]['params']}")
    test = run_test(TEST_SEEDS, best, with_agent=not a.no_agent)
    abl_p = FusionParams(**{**{k: getattr(best, k) for k in GRID}, "sound_delay_correction": False})
    ablation = run_test(TEST_SEEDS, abl_p, with_agent=False)
    no_weather = run_test(TEST_SEEDS, best, with_agent=False, use_weather=False)
    robust = study(TEST_SEEDS, table[0]["params"])
    cal = calibrate(best)
    dop = run_test(TEST_SEEDS, FusionParams.from_dict({**best.to_dict(), "use_doppler": True}), with_agent=False)
    Path(a.out_md).parent.mkdir(parents=True, exist_ok=True)
    write_markdown(Path(a.out_md), best, table, test, ablation, no_weather, robustness_markdown(robust, TEST_SEEDS), cal, dop)
    Path(a.out_json).write_text(json.dumps({"best_params": {k: getattr(best, k) for k in GRID}, "test": test,
                                            "ablation_no_sound_delay": ablation, "ablation_no_weather": no_weather, "joint_vs_independent": robust, "variant_doppler": dop,
                                            "calibration": {k: v for k, v in cal.items() if k != "curve"},
                                            "dev_grid_top10": table[:10]}, indent=2))
    print(f"track F1 {test['track_matching']['f1']}  unknown F1 {test['unknown_flag']['f1']}  "
          f"noise FAR {test['false_alarm_rate_noise']}  | ablation track F1 {ablation['track_matching']['f1']}")
    print(f"wrote {a.out_md} and {a.out_json} in {time.time() - t:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
