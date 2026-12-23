"""Fit the weights in ``agent/assess.py`` on tuning seeds.

    python -m skywatch.eval.fit_assessment            # print the WEIGHTS table to paste into assess.py

The seeds are disjoint from the benchmark's dev and test seeds, so `skywatch agent-bench` stays
held out. Refit after a change to the fusion thresholds or the simulator, and check the result with
the agent benchmark gate.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np

from ..agent.assess import FEATURES, KINDS, features

FIT_SEEDS = list(range(2000, 2060))


def incident_rows(seed: int) -> list[tuple[int, list[float], str]]:
    from ..pipeline import run_fusion
    from ..sim.synthetic import generate
    from .agent_bench import incident_truth
    sc = generate(seed=seed)
    out = run_fusion(sc.stations, sc.tracks, sc.events, weather=sc.context.get("weather"))
    ev = {e.event_id: e for e in sc.events}
    rows = []
    for inc in out.incidents:
        res = [r for r in (out.result_for(e) for e in inc.event_ids) if r]
        x = features([ev[e].to_dict() for e in inc.event_ids], [r.to_dict() for r in res], inc.corroborated)
        rows.append((seed, x, incident_truth(inc, ev)[0]))
    return rows


def fit(x: Any, y: Any, l2: float = 1.0, steps: int = 4000) -> Any:
    """Softmax regression by gradient descent on standardised features. Returns raw-unit weights (kinds x features+1)."""
    mu, sd = x.mean(0), x.std(0) + 1e-9
    z = np.c_[(x - mu) / sd, np.ones(len(x))]
    onehot = np.eye(len(KINDS))[y]
    w = np.zeros((z.shape[1], len(KINDS)))
    for _ in range(steps):
        p = np.exp(z @ w)
        p /= p.sum(1, keepdims=True)
        penalty = l2 * w
        penalty[-1] = 0
        w -= (z.T @ (p - onehot) + penalty) / len(x)
    raw = w[:-1] / sd[:, None]
    return np.r_[raw, (w[-1] - mu @ raw)[None]].T


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    with ProcessPoolExecutor(a.jobs) as ex:
        rows = [r for rs in ex.map(incident_rows, FIT_SEEDS) for r in rs]
    rows = [r for r in rows if r[2] in KINDS]
    g = np.array([r[0] for r in rows])
    x = np.array([r[1] for r in rows])
    y = np.array([KINDS.index(r[2]) for r in rows])
    p = np.zeros((len(y), len(KINDS)))
    for k in range(5):   # cross-validated by scenario, so incidents of one seed never straddle the split
        m = g % 5 == k
        z = np.c_[x[m], np.ones(m.sum())] @ fit(x[~m], y[~m]).T
        p[m] = np.exp(z - z.max(1, keepdims=True))
        p[m] /= p[m].sum(1, keepdims=True)
    print(f"{len(y)} incidents, seeds {FIT_SEEDS[0]}-{FIT_SEEDS[-1]}; 5-fold accuracy {(p.argmax(1) == y).mean():.3f}, "
          f"log loss {-np.log(p[np.arange(len(y)), y]).mean():.3f}")
    print(f"# features: {', '.join(FEATURES)}, bias")
    for kind, row in zip(KINDS, fit(x, y)):
        print(f'    "{kind}": ({", ".join(f"{v:.3f}" for v in row)}),')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
