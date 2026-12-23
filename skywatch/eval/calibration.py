"""Posterior calibration (#13): are the fusion's probabilities honest?

When the matcher says "p = 0.8 this was KLM1234", it should be right about 80% of the time.
Two questions are scored on labelled events:

* ``match``: the posterior of the best ADS-B candidate vs. whether that candidate is the
  true aircraft (aircraft-like events only).
* ``unknown``: p_unknown vs. whether the source really had no ADS-B.

:func:`reliability` bins predictions (the reliability diagram), :func:`ece` is the expected
calibration error, and :func:`fit_temperature` finds one scalar T that divides every
log-likelihood before the posterior is normalised (temperature scaling). T > 1 softens
over-confident posteriors, T < 1 sharpens timid ones. It is fit on dev seeds only and changes
no ranking: the best candidate stays the best, only the probabilities move.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

from ..fusion.matcher import Candidate, FusionParams, MatchResult, decide
from ..models import AcousticEvent
from .metrics import parse_truth


def pairs(events: Iterable[AcousticEvent], results: Iterable[MatchResult]) -> dict[str, list[tuple[float, bool]]]:
    ev = {e.event_id: e for e in events}
    out: dict[str, list[tuple[float, bool]]] = {"match": [], "unknown": []}
    for r in results:
        e = ev.get(r.event_id)
        if e is None or not e.truth:
            continue
        kind, ident, _ = parse_truth(e.truth)
        if kind == "noise":
            continue
        out["unknown"].append((r.p_unknown, kind == "unknown"))
        if r.candidates:
            best = r.candidates[0]
            out["match"].append((best.posterior, kind == "adsb" and best.icao24 == ident))
    return out


def reliability(ps: list[tuple[float, bool]], n_bins: int = 10) -> list[dict[str, Any]]:
    bins: list[dict[str, Any]] = []
    for i in range(n_bins):
        lo, hi = i / n_bins, (i + 1) / n_bins
        sel = [(p, y) for p, y in ps if lo <= p < hi or (i == n_bins - 1 and p == 1.0)]
        if sel:
            bins.append({"lo": lo, "hi": hi, "n": len(sel), "mean_pred": round(sum(p for p, _ in sel) / len(sel), 4),
                         "frac_true": round(sum(y for _, y in sel) / len(sel), 4)})
    return bins


def ece(ps: list[tuple[float, bool]], n_bins: int = 10) -> float:
    n = len(ps)
    if not n:
        return 0.0
    return round(sum(b["n"] / n * abs(b["mean_pred"] - b["frac_true"]) for b in reliability(ps, n_bins)), 4)


def brier(ps: list[tuple[float, bool]]) -> float:
    return round(sum((p - y) ** 2 for p, y in ps) / len(ps), 4) if ps else 0.0


def nll_true_hypothesis(scored: dict[str, tuple[AcousticEvent, list[Candidate]]], p: FusionParams) -> float:
    """Mean negative log posterior of the true hypothesis (true track, or the null for no-ADS-B
    sources). Events whose true aircraft is not among the candidates are skipped."""
    tot, n = 0.0, 0
    for ev, cands in scored.values():
        if not ev.truth:
            continue
        kind, ident, _ = parse_truth(ev.truth)
        if kind == "noise":
            continue
        r = decide(ev, cands, p)
        if kind == "unknown":
            q = r.p_unknown
        else:
            # all candidates' posteriors: decide() keeps only the top 5 in the result
            q = next((c.posterior for c in r.candidates if c.icao24 == ident), None)  # type: ignore[assignment]
            if q is None:
                continue
        tot -= math.log(max(q, 1e-6))
        n += 1
    return tot / n if n else 0.0


def fit_temperature(scored_sets: list[dict[str, tuple[AcousticEvent, list[Candidate]]]], p: FusionParams,
                    grid: Iterable[float] | None = None) -> tuple[float, list[tuple[float, float]]]:
    """Grid search T on dev data (log-spaced 0.25..8). Returns (best T, [(T, NLL), ...])."""
    grid = list(grid) if grid is not None else [round(0.25 * 2 ** (k / 4), 4) for k in range(21)]
    curve = []
    for t in grid:
        q = FusionParams.from_dict({**p.to_dict(), "temperature": t})
        curve.append((t, sum(nll_true_hypothesis(s, q) for s in scored_sets) / max(len(scored_sets), 1)))
    best = min(curve, key=lambda x: x[1])[0]
    return best, curve


def summary(sets: Iterable[tuple[list[AcousticEvent], list[MatchResult]]]) -> dict[str, Any]:
    """Calibration over several scenarios. Each is scored on its own: event ids repeat across seeds."""
    ps: dict[str, list[tuple[float, bool]]] = {"match": [], "unknown": []}
    for events, results in sets:
        for k, v in pairs(events, results).items():
            ps[k] += v
    return {k: {"n": len(v), "ece": ece(v), "brier": brier(v), "bins": reliability(v)} for k, v in ps.items()}


def ascii_diagram(bins: list[dict[str, Any]], width: int = 30) -> str:
    rows = []
    for b in bins:
        bar = round(b["frac_true"] * width)
        mark = round(b["mean_pred"] * width)
        line = ["#" if i < bar else " " for i in range(width)]
        if 0 <= mark < width:
            line[mark] = "|"
        rows.append(f"{b['lo']:.1f}-{b['hi']:.1f} [{''.join(line)}] pred {b['mean_pred']:.2f} true {b['frac_true']:.2f} n={b['n']}")
    return "\n".join(rows)
