"""Does persistent calibration help? Short sessions from the same nodes, with and without priors.

Each synthetic "day" is a short session (few confident passes) from the same three nodes, whose
true clock offsets stay fixed (plus a small daily random-walk drift). Without priors every
session starts from zero; with priors it starts from yesterday's posterior.
"""

from __future__ import annotations

import random
import statistics
from typing import Any

from ..fusion.clock_prior import ClockPriors
from ..pipeline import run_fusion
from ..sim.synthetic import generate


def study(days: int = 8, minutes: float = 15.0, seed0: int = 500, drift_s_per_day: float = 0.05) -> dict[str, Any]:
    rng = random.Random(seed0)
    true = {"node-A": 0.0, "node-B": 2.8, "node-C": -1.6}
    priors = ClockPriors(None, drift_var_s2_per_h=drift_s_per_day ** 2 / 24)
    rows: list[dict[str, Any]] = []
    fresh_all: list[float] = []
    prior_all: list[float] = []
    t_now = 0.0
    for d in range(days):
        true = {k: v + rng.gauss(0, drift_s_per_day) for k, v in true.items()} | {"node-A": 0.0}
        sc = generate(seed=seed0 + d, duration_s=minutes * 60)
        for e in sc.events:  # impose the persistent clocks on this session's events
            e.t_obs += true[e.node_id] - sc.true_clock_offsets[e.node_id]
        t_now += 86_400
        errs = {}
        for mode in ("fresh", "prior"):
            init = priors.initial_offsets(now=t_now) if mode == "prior" else None
            out = run_fusion(sc.stations, sc.tracks, sc.events, initial_offsets=init, weather=sc.context["weather"])
            off = {s.node_id: s.clock_offset_s for s in out.stations}
            errs[mode] = statistics.mean(abs(off[n] - true[n]) for n in ("node-B", "node-C"))
            if mode == "prior":
                priors.observe(out.clock_evidence, now=t_now)
        fresh_all.append(errs["fresh"])
        prior_all.append(errs["prior"])
        rows.append({"day": d + 1, "fresh_mae_s": round(errs["fresh"], 3), "prior_mae_s": round(errs["prior"], 3),
                     "posterior_std_s": {k: round(b.std_s, 3) for k, b in priors.beliefs.items()}})
    return {"days": days, "minutes_per_session": minutes, "rows": rows,
            "fresh_mae_s": round(statistics.mean(fresh_all), 3), "prior_mae_s": round(statistics.mean(prior_all), 3)}
