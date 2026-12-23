"""Joint multi-node likelihood for chained matches (#9).

Per-event decisions treat each node alone. But if aircraft X was clearly heard by node A at the
time its track predicts, that is evidence X also explains the matching peak at node B. Here every
candidate track T for an event at node n gains

    w * sum over other nodes m of  clip( max over m's events of  log BF_m(T) , 0, cap )

where log BF_m(T) = ll_m(T) - (log null_prior + ll_m(null)) is how much better T explains an event at
m than "no ADS-B source", restricted to events from the **same pass** (CPA emission times within
``pass_window_s``). Only corroboration counts (a node that missed the aircraft is weak evidence: it may
be noisy, shielded or offline), and it is capped so one very confident node cannot carry a bad match.
Decision-only: it reuses cached geometry, so the Replay slider is instant.
"""

from __future__ import annotations

import dataclasses
import math
from collections import defaultdict
from collections.abc import Callable

from ..models import AcousticEvent
from .matcher import Candidate, FusionParams, MatchResult, null_log_likelihood

PASS_WINDOW_S = 90.0
CAP = 6.0


def _t_cpa(ev: AcousticEvent, c: Candidate, p: FusionParams) -> float:
    return ev.t_obs - c.dt_s - c.cpa_range_m / p.c


def joint_redecide(scored: dict[str, tuple[AcousticEvent, list[Candidate]]], p: FusionParams,
                   decide: Callable[[AcousticEvent, list[Candidate], FusionParams], MatchResult]) -> list[MatchResult]:
    w = p.joint_weight
    # per track: (node, t_cpa, log BF) for every event that has it as a candidate
    support: dict[str, list[tuple[str, float, float]]] = defaultdict(list)
    for ev, cands in scored.values():
        base = math.log(p.null_prior) + null_log_likelihood(ev, p)
        for c in cands:
            support[c.icao24].append((ev.node_id, _t_cpa(ev, c, p), c.log_likelihood - base))
    out = []
    for ev, cands in scored.values():
        new = []
        for c in cands:
            t0 = _t_cpa(ev, c, p)
            best: dict[str, float] = {}
            for node, t, bf in support[c.icao24]:
                if node != ev.node_id and abs(t - t0) <= PASS_WINDOW_S:
                    best[node] = max(best.get(node, 0.0), min(max(bf, 0.0), CAP))
            bonus = w * sum(best.values())
            new.append(dataclasses.replace(c, log_likelihood=c.log_likelihood + bonus) if bonus else c)
        r = decide(ev, new, p)
        if any(n is not o for n, o in zip(new, cands)) and r.status == "matched" and r.candidates:
            r.notes.append("joint multi-node likelihood: other nodes heard this pass")
        out.append(r)
    return out
