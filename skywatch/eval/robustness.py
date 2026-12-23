"""Joint vs. one-event-at-a-time matching in different skies, with confidence intervals.

The headline benchmark has one kind of sky: 45 aircraft an hour over three nodes. Matching is hardest
in a busy sky, and a single microphone has neither bearings nor neighbours. Each scenario runs both
matchers on the same seeds, and seeds are resampled (paired bootstrap) to give a 95% interval on the
metrics and on their difference, so luck with a handful of seeds is not mistaken for progress.
"""

from __future__ import annotations

import multiprocessing
import os
from collections.abc import Callable
from typing import Any

import numpy as np

from ..fusion.matcher import FusionParams
from ..pipeline import redecide, run_fusion
from ..sim.synthetic import Scenario, generate
from .metrics import EvalResult, evaluate, merge

# thresholds tuned for the older matcher; it is the reference every change is compared with
INDEPENDENT = {"joint_association": False, "null_prior": 0.25, "unknown_threshold": 0.6, "noise_threshold": 0.55}

SCENARIOS: dict[str, str] = {
    "standard": "45 aircraft per hour, three nodes",
    "quiet": "15 aircraft per hour, three nodes",
    "busy": "120 aircraft per hour, three nodes",
    "single_mic": "45 aircraft per hour, one node without bearings",
}
N_ADSB = {"quiet": 15, "busy": 120}

METRICS: dict[str, Callable[[dict[str, Any]], float]] = {
    "track_f1": lambda m: m["track_matching"]["f1"],
    "wrong_aircraft_rate": lambda m: wrong_aircraft_rate(m),
    "unknown_f1": lambda m: m["unknown_flag"]["f1"],
    "noise_false_alarm_rate": lambda m: m["false_alarm_rate_noise"],
    "hidden_object_recall": lambda m: m["hidden_objects"]["recall"],
}


def wrong_aircraft_rate(m: dict[str, Any]) -> float:
    """Share of events from ADS-B aircraft that are matched to a different aircraft."""
    c, tm = m["counts"], m["track_matching"]
    n = sum(v for k, v in c.items() if k.startswith("adsb->"))
    wrong = tm["fp"] - c.get("noise->matched", 0) - c.get("unknown->matched", 0)
    return wrong / n if n else 0.0


def scenario(kind: str, seed: int) -> Scenario:
    sc = generate(seed=seed, n_adsb=N_ADSB.get(kind, 45))
    if kind == "single_mic":
        sc.stations = [s for s in sc.stations if s.node_id == "node-B"]
        sc.events = [e for e in sc.events if e.node_id == "node-B"]
    return sc


def _run(job: tuple[str, int, dict[str, Any]]) -> tuple[EvalResult, EvalResult]:
    kind, seed, params = job
    sc = scenario(kind, seed)
    wx = sc.context.get("weather")
    joint = run_fusion(sc.stations, sc.tracks, sc.events, FusionParams.from_dict(params), weather=wx)
    old_p = FusionParams.from_dict(INDEPENDENT)
    old = run_fusion(sc.stations, sc.tracks, sc.events, old_p, weather=wx)
    return evaluate(sc.events, old.results), evaluate(sc.events, joint.results)


def pool_map(fn: Callable[[Any], Any], jobs: list[Any]) -> list[Any]:
    """Order-preserving map over processes; every job is seeded, so the result does not depend on it."""
    with multiprocessing.Pool(min(os.cpu_count() or 1, len(jobs))) as pool:
        return pool.map(fn, jobs, chunksize=1)


def paired_bootstrap(old: list[EvalResult], new: list[EvalResult], n: int = 500, seed: int = 0) -> dict[str, Any]:
    """{metric: {old, new, new_ci, diff, diff_ci}}, resampling whole seeds."""
    rng = np.random.default_rng(seed)
    a, b = merge(old), merge(new)
    draws: dict[str, list[tuple[float, float]]] = {k: [] for k in METRICS}
    for _ in range(n):
        idx = rng.integers(0, len(new), len(new))
        ma, mb = merge([old[i] for i in idx]), merge([new[i] for i in idx])
        for k, f in METRICS.items():
            draws[k].append((f(ma), f(mb)))
    out = {}
    for k, f in METRICS.items():
        d = np.array(draws[k])
        ci = np.percentile(d[:, 1], [2.5, 97.5])
        dci = np.percentile(d[:, 1] - d[:, 0], [2.5, 97.5])
        out[k] = {"old": round(f(a), 4), "new": round(f(b), 4), "new_ci": [round(float(x), 4) for x in ci],
                  "diff": round(f(b) - f(a), 4), "diff_ci": [round(float(x), 4) for x in dci]}
    return out


def study(seeds: list[int], params: dict[str, Any], kinds: list[str] | None = None) -> dict[str, Any]:
    kinds = kinds or list(SCENARIOS)
    jobs = [(k, s, params) for k in kinds for s in seeds]
    res = pool_map(_run, jobs)
    out = {}
    for i, k in enumerate(kinds):
        part = res[i * len(seeds):(i + 1) * len(seeds)]
        out[k] = paired_bootstrap([o for o, _ in part], [n for _, n in part])
    return out


def score_grid(job: tuple[str, int, list[dict[str, Any]]]) -> list[EvalResult]:
    """Dev-seed worker for the threshold search: geometry once, then every setting."""
    kind, seed, combos = job
    sc = scenario(kind, seed)
    o = run_fusion(sc.stations, sc.tracks, sc.events, FusionParams(), weather=sc.context.get("weather"))
    return [evaluate(sc.events, redecide(o.scored, FusionParams.from_dict(c))) for c in combos]


def markdown(res: dict[str, Any], seeds: list[int]) -> str:
    names = {"track_f1": "Track matching F1", "wrong_aircraft_rate": "Wrong-aircraft rate",
             "unknown_f1": "Unknown flag F1", "noise_false_alarm_rate": "Noise false-alarm rate",
             "hidden_object_recall": "Hidden objects flagged"}
    rows = []
    for k, ms in res.items():
        for m, v in ms.items():
            lo, hi = v["diff_ci"]
            sure = "" if lo > 0 or hi < 0 else " (not significant)"
            rows.append(f"| {k} | {names[m]} | {v['old']:.3f} | {v['new']:.3f} [{v['new_ci'][0]:.3f}, {v['new_ci'][1]:.3f}] "
                        f"| {v['diff']:+.3f} [{lo:+.3f}, {hi:+.3f}]{sure} |")
    desc = "\n".join(f"* **{k}**: {SCENARIOS[k]}" for k in res)
    return f"""
## Joint association vs. one event at a time

The matcher explains all events of a node together (`fusion/association.py`): one aircraft pass causes at
most one event, and bird, wind and road noise compete with aircraft as causes. The older matcher decided
each event alone and cut noise on the classifier output. Both run on the same {len(seeds)} held-out seeds
({seeds[0]} to {seeds[-1]}), each with its own tuned thresholds. Brackets are 95% intervals from resampling
seeds; the change is paired. Wrong-aircraft rate is the share of ADS-B aircraft events matched to a
different aircraft.

{desc}

| sky | metric | one at a time | joint | change |
|---|---|---|---|---|
""" + "\n".join(rows) + "\n"
