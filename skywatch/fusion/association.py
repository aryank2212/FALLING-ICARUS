"""Joint probabilistic association of one node's events with track passes and noise.

`matcher.decide` looks at one event at a time. It cannot know that the same aircraft pass explains
the neighbouring peak better, and "bird, wind or road" is only a cut on the classifier output, so a
noise event close to an aircraft's predicted time is matched to that aircraft.

Here all events of a node are explained together. Each event has exactly one cause:

* an ADS-B track pass (likelihoods from `matcher.score_candidate`), which causes at most one event,
* an aircraft without ADS-B, at relative rate ``null_prior``,
* a non-aircraft sound, at relative rate ``noise_prior``, scored with the classifier's noise classes.

The marginal probability of every cause is computed with loopy belief propagation on the event/pass
graph (Williams & Lau, 2014, "Approximate evaluation of marginal association probabilities with
belief propagation"), which always converges for this graph. Unlike a one-to-one *assignment*
(`assignment.py`) this keeps probabilities: an event that loses its pass to a better one is
re-weighed between the remaining causes instead of falling to "unknown".

An event is weighed together with the events up to ``CONTEXT_S`` before and after it at its node. That is
enough (a longer window changes at most 1 decision in 200 and does not make them more accurate), and it
means live mode can reach exactly the batch answer once that much time has passed.

A pass that nobody heard is not held against its track: in real recordings most quiet passes are
masked by louder traffic, so silence says little.
"""

from __future__ import annotations

import bisect
import dataclasses
import math
from collections import defaultdict
from collections.abc import Iterable

import numpy as np

from ..models import AIRCRAFT_CLASSES, NOISE_CLASSES, AcousticEvent
from .doppler import NULL_LOG_RATIO_RANGE
from .matcher import Candidate, FusionParams, MatchResult, finish

Scored = dict[str, tuple[AcousticEvent, list[Candidate]]]

CONTEXT_S = 60.0      # events further apart than this do not compete
PASS_TOL_S = 8.0      # predicted peaks of one aircraft this close belong to the same pass
MIN_ODDS = 1e-4       # track vs. no-track odds below this cannot influence a decision
AMBIGUOUS_RATIO = 0.5  # note the runner-up when it is at least this likely relative to the best


def unmatched_log_rates(ev: AcousticEvent, p: FusionParams) -> tuple[float, float]:
    """Log rate density of this event under (aircraft without ADS-B, non-aircraft sound)."""
    common = -math.log(p.null_time_window_s)
    if ev.bearing_deg is not None:
        common -= math.log(360.0)
    if p.use_doppler and ev.doppler_ratio:
        common -= math.log(NULL_LOG_RATIO_RANGE)
    air = 0.05 + 0.95 * ev.p_aircraft / len(AIRCRAFT_CLASSES)
    noise = (0.05 + 0.95 * sum(ev.class_probs.get(c, 0.0) for c in NOISE_CLASSES)) / len(NOISE_CLASSES)
    return (common + math.log(max(p.null_prior, 1e-12) * air),
            common + math.log(max(p.noise_prior, 1e-12) * noise))


def marginals(odds: np.ndarray, max_iter: int = 200, tol: float = 1e-6) -> np.ndarray:
    """``odds[i, j]``: likelihood of pass i causing event j over the event's unmatched likelihood.
    Returns the effective odds after every pass is limited to one event; P(i caused j) is
    ``out[i, j] / (1 + out[:, j].sum())``."""
    nu = np.ones_like(odds)
    mu = odds
    for _ in range(max_iter):
        prod = odds * nu
        mu = odds / (1.0 + prod.sum(axis=1, keepdims=True) - prod)
        new = 1.0 / (1.0 + mu.sum(axis=0, keepdims=True) - mu)
        done = float(np.abs(new - nu).max()) < tol
        nu = new
        if done:
            break
    return mu


def _passes(items: list[tuple[AcousticEvent, list[Candidate]]]) -> dict[tuple[int, int], int]:
    """(event index, candidate index) -> pass id. Predicted peak times of one aircraft are chained in
    time order, so a helicopter circling a node has several passes and may explain several events."""
    times: dict[str, list[tuple[float, int, int]]] = defaultdict(list)
    for j, (ev, cands) in enumerate(items):
        for k, c in enumerate(cands):
            times[c.icao24].append((ev.t_obs - c.dt_s, j, k))
    out: dict[tuple[int, int], int] = {}
    n = -1
    for ts in times.values():
        last = -math.inf
        for t, j, k in sorted(ts):
            if t - last > PASS_TOL_S:
                n += 1
            out[j, k] = n
            last = t
    return out


def _components(edges: dict[tuple[int, int], float]) -> list[tuple[list[int], list[int]]]:
    """Connected (passes, events) groups of the sparse pass/event graph."""
    parent: dict[tuple[str, int], tuple[str, int]] = {}

    def find(x: tuple[str, int]) -> tuple[str, int]:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j in edges:
        parent[find(("pass", i))] = find(("event", j))
    groups: dict[tuple[str, int], tuple[list[int], list[int]]] = defaultdict(lambda: ([], []))
    for node in list(parent):
        groups[find(node)][0 if node[0] == "pass" else 1].append(node[1])
    return list(groups.values())


def _associate_node(items: list[tuple[AcousticEvent, list[Candidate]]], p: FusionParams, target: int) -> MatchResult:
    """Decide ``items[target]`` given all of ``items`` (one node, in time order)."""
    temp = p.temperature if p.temperature > 0 else 1.0
    pass_of = _passes(items)
    rates = [unmatched_log_rates(ev, p) for ev, _ in items]
    p_none = []     # per event: (relative weight of "aircraft without ADS-B", of "noise"), summing to 1
    edges: dict[tuple[int, int], float] = {}
    for j, (_, cands) in enumerate(items):
        air, noise = (r / temp for r in rates[j])
        m = max(air, noise)
        total = m + math.log(math.exp(air - m) + math.exp(noise - m))
        p_none.append((math.exp(air - total), math.exp(noise - total)))
        for k, c in enumerate(cands):
            odds = math.exp(min(c.log_likelihood / temp - total, 700.0))
            if odds >= MIN_ODDS:
                key = (pass_of[j, k], j)
                edges[key] = max(edges.get(key, 0.0), odds)

    eff: dict[tuple[int, int], float] = {}
    for ps, es in _components(edges):
        pi, ei = {x: a for a, x in enumerate(ps)}, {x: b for b, x in enumerate(es)}
        odds_m = np.zeros((len(ps), len(es)))
        members = [(i, j) for i in ps for j in es if (i, j) in edges]
        for i, j in members:
            odds_m[pi[i], ei[j]] = edges[i, j]
        mu = marginals(odds_m)
        for i, j in members:
            eff[i, j] = float(mu[pi[i], ei[j]])

    sums: dict[int, float] = defaultdict(float)
    for (_, j), v in eff.items():
        sums[j] += v
    j = target
    ev, cands = items[j]
    z = 1.0 + sums[j]
    p_air, p_noise = p_none[j][0] / z, p_none[j][1] / z
    aircraft = max(1.0 - p_noise, 1e-12)        # posteriors shown per candidate are given "an aircraft"
    p_unknown = min(p_air / aircraft, 1.0)
    ranked = sorted((dataclasses.replace(c, posterior=round(eff.get((pass_of[j, k], j), 0.0) / z / aircraft, 4))
                     for k, c in enumerate(cands)), key=lambda c: (-c.posterior, -c.log_likelihood))
    best = ranked[0] if ranked else None
    notes: list[str] = []
    if p_noise >= p.noise_posterior:
        status, conf = "noise", p_noise
        notes.append(f"a non-aircraft sound explains this with probability {p_noise:.2f}")
    elif best is None or best.posterior <= 0.0 or p_unknown >= p.unknown_threshold:
        status, conf = "unknown", p_unknown
    elif p_noise >= p.match_noise_limit:
        status, conf = "noise", p_noise
        notes.append(f"the timing fits {best.callsign or best.icao24}, but the sound may not be an aircraft "
                     f"(p(noise) {p_noise:.2f})")
    else:
        status, conf = "matched", best.posterior
        if len(ranked) > 1 and ranked[1].posterior >= AMBIGUOUS_RATIO * best.posterior:
            r = ranked[1]
            notes.append(f"ambiguous: {r.callsign or r.icao24} fits almost as well "
                         f"({r.posterior:.2f} vs. {best.posterior:.2f})")
    if best is not None and status != "matched":
        solo = max(cands, key=lambda c: c.log_likelihood)
        if solo.log_likelihood > max(rates[j]) and status == "unknown":
            notes.append(f"{solo.callsign or solo.icao24} is close, but its pass fits another event at this node better")
    return finish(ev, ranked, p, status, conf, p_unknown, rates[j][0] - math.log(max(p.null_prior, 1e-12)),
                      notes, p_noise)


def associate(scored: Scored, p: FusionParams, only: Iterable[str] | None = None) -> list[MatchResult]:
    """Match results for the events in ``only`` (default: all of ``scored``), in that order."""
    per_node: dict[str, list[tuple[float, str]]] = defaultdict(list)
    for eid, (ev, _) in scored.items():
        per_node[ev.node_id].append((ev.t_obs, eid))
    for times in per_node.values():
        times.sort()   # a fixed order, so results do not depend on the order events arrived in
    out = []
    for eid in scored if only is None else only:
        ev = scored[eid][0]
        times = per_node[ev.node_id]
        lo = bisect.bisect_left(times, ev.t_obs - CONTEXT_S, key=lambda x: x[0])
        hi = bisect.bisect_right(times, ev.t_obs + CONTEXT_S, key=lambda x: x[0])
        near = [e for _, e in times[lo:hi]]
        out.append(_associate_node([scored[e] for e in near], p, near.index(eid)))
    return out
