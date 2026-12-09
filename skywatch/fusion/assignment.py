"""Global one-to-one event <-> track-pass assignment per node (#8).

Per-event decisions are greedy: two loudness peaks heard by one node a few seconds apart
can both pick the same aircraft, although one pass of one aircraft makes one peak. Here,
per node, every *track pass* (an aircraft and its predicted loudness-peak time) may explain
at most one event. Events that share candidate passes form small conflict groups, solved
exactly with the Hungarian algorithm on -log posterior, where "unidentified" is always an
allowed choice for each event (it is not a shared resource). An event that loses its best
pass is re-decided without it, so its posterior and status are honest about the change.

A helicopter circling a node produces several passes with different predicted peak times;
those stay separate, so it can still explain several events.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable

import numpy as np

from ..models import AcousticEvent
from .matcher import Candidate, FusionParams, MatchResult

PASS_TOL_S = 8.0       # predicted peaks this close belong to the same pass
MIN_POSTERIOR = 0.02   # ignore candidates that barely register


def hungarian(cost: np.ndarray) -> list[int]:
    """Minimum-cost assignment for an n x m cost matrix with n <= m. Returns column per row."""
    n, m = cost.shape
    if n > m:
        raise ValueError("needs rows <= columns")
    INF = float("inf")
    u, v = [0.0] * (n + 1), [0.0] * (m + 1)
    p, way = [0] * (m + 1), [0] * (m + 1)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [INF] * (m + 1)
        used = [False] * (m + 1)
        while True:
            used[j0] = True
            i0, delta, j1 = p[j0], INF, 0
            for j in range(1, m + 1):
                if not used[j]:
                    cur = cost[i0 - 1, j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j], way[j] = cur, j0
                    if minv[j] < delta:
                        delta, j1 = minv[j], j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    out = [-1] * n
    for j in range(1, m + 1):
        if p[j]:
            out[p[j] - 1] = j - 1
    return out


def _pass_key(ev: AcousticEvent, c: Candidate) -> tuple[str, float]:
    return c.icao24, ev.t_obs - c.dt_s   # predicted loudness-peak time at the node


def resolve(scored: dict[str, tuple[AcousticEvent, list[Candidate]]], results: list[MatchResult],
            p: FusionParams, decide: Callable[[AcousticEvent, list[Candidate], FusionParams], MatchResult]) -> list[MatchResult]:
    """Return results where no node uses one track pass for two events."""
    by_id = {r.event_id: r for r in results}
    per_node: dict[str, list[str]] = defaultdict(list)
    for eid, (ev, _) in scored.items():
        if eid in by_id:
            per_node[ev.node_id].append(eid)
    changed: dict[str, MatchResult] = {}
    for eids in per_node.values():
        # pass ids: cluster candidate peak times per aircraft
        passes: dict[str, list[tuple[float, int]]] = defaultdict(list)   # icao -> [(t_peak, pass_id)]
        n_pass = 0
        ev_pass: dict[str, dict[int, Candidate]] = {}
        for eid in eids:
            ev, _ = scored[eid]
            ev_pass[eid] = {}
            for c in by_id[eid].candidates:
                if c.posterior < MIN_POSTERIOR:
                    continue
                icao, t = _pass_key(ev, c)
                pid = next((k for tt, k in passes[icao] if abs(tt - t) <= PASS_TOL_S), None)
                if pid is None:
                    pid, n_pass = n_pass, n_pass + 1
                    passes[icao].append((t, pid))
                ev_pass[eid][pid] = c
        # connected components over shared passes
        owner: dict[int, list[str]] = defaultdict(list)
        for eid, pm in ev_pass.items():
            for pid in pm:
                owner[pid].append(eid)
        parent = {e: e for e in eids}

        def find(x: str, parent: dict[str, str] = parent) -> str:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        for es in owner.values():
            for e in es[1:]:
                parent[find(e)] = find(es[0])
        groups: dict[str, list[str]] = defaultdict(list)
        for e in eids:
            groups[find(e)].append(e)
        for grp in groups.values():
            pids = sorted({pid for e in grp for pid in ev_pass[e]})
            if len(grp) < 2 or not pids or all(len(owner[pid]) < 2 for pid in pids):
                continue
            n, k = len(grp), len(pids)
            big = 1e6
            cost = np.full((n, k + n), big)
            for i, e in enumerate(grp):
                r = by_id[e]
                for j, pid in enumerate(pids):
                    cj = ev_pass[e].get(pid)
                    if cj is not None:
                        cost[i, j] = -math.log(max(cj.posterior, 1e-9))
                cost[i, k + i] = -math.log(max(r.p_unknown, 1e-9))   # "none of these passes"
            cols = hungarian(cost)
            for i, e in enumerate(grp):
                r = by_id[e]
                if r.status != "matched" or not r.candidates:
                    continue
                best_pid = next((pid for pid, c in ev_pass[e].items() if c is r.candidates[0]), None)
                if best_pid is None or (cols[i] < k and pids[cols[i]] == best_pid):
                    continue
                # remove the passes the other events in this group were given, then decide again
                taken = {(ev_pass[e][pids[cols[x]]].icao24, ev_pass[e][pids[cols[x]]].dt_s)
                         for x in range(n) if x != i and cols[x] < k and pids[cols[x]] in ev_pass[e]}
                ev, cands = scored[e]
                nr = decide(ev, [c for c in cands if (c.icao24, round(c.dt_s, 2)) not in taken], p)
                nr.notes.append("one-to-one assignment: its best pass fits another event at this node better")
                changed[e] = nr
    return [changed.get(r.event_id, r) for r in results]
