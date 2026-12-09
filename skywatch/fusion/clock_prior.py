"""Bayesian persistent self-calibration (#10).

`calibration.estimate_offsets` looks at one session. A node that only hears three confident
passes in a quiet hour never gets corrected, and every restart forgets what was learnt. Here each
node's clock offset is a Gaussian belief that persists between sessions (``calibration.json`` in
the data dir) and evolves as a random walk:

* predict: variance grows by ``drift_var_s2_per_h`` per hour since the last update (clocks drift;
  an NTP-synced phone drifts little, a free-running ESP32 a lot),
* update: each session's estimate (offset and its standard error) is fused by inverse variance
  (a 1-D Kalman filter).

A session starts from the posterior mean when it is reasonably certain (std below
``apply_below_std_s``), so a node calibrated yesterday is right from the first event today. Only
used for live data and recorded sessions of real nodes: replays of synthetic scenarios reuse node
ids with different clocks and must never share a prior.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class ClockBelief:
    node_id: str
    mean_s: float = 0.0
    var_s2: float = 25.0           # uninformed: +-5 s
    n_sessions: int = 0
    n_passes: int = 0
    updated_at: float = 0.0

    @property
    def std_s(self) -> float:
        return math.sqrt(self.var_s2)

    def predicted(self, now: float, drift_var_s2_per_h: float) -> ClockBelief:
        if not self.n_sessions:
            return self
        h = max(0.0, now - self.updated_at) / 3600.0
        return ClockBelief(self.node_id, self.mean_s, min(25.0, self.var_s2 + drift_var_s2_per_h * h),
                           self.n_sessions, self.n_passes, self.updated_at)

    def update(self, offset_s: float, se_s: float, n_passes: int, now: float, drift_var_s2_per_h: float) -> ClockBelief:
        p = self.predicted(now, drift_var_s2_per_h)
        r = max(se_s, 0.02) ** 2
        k = p.var_s2 / (p.var_s2 + r)
        return ClockBelief(self.node_id, round(p.mean_s + k * (offset_s - p.mean_s), 4), round((1 - k) * p.var_s2, 6),
                           p.n_sessions + 1, p.n_passes + n_passes, now)


class ClockPriors:
    def __init__(self, path: str | Path | None, drift_var_s2_per_h: float = 0.01, apply_below_std_s: float = 1.0):
        self.path = Path(path) if path else None
        self.drift = drift_var_s2_per_h
        self.apply_below = apply_below_std_s
        self.beliefs: dict[str, ClockBelief] = {}
        if self.path and self.path.exists():
            for d in json.loads(self.path.read_text()).get("nodes", []):
                self.beliefs[d["node_id"]] = ClockBelief(**d)

    def initial_offsets(self, now: float | None = None) -> dict[str, float]:
        """Offsets to start a session from: posterior means that are certain enough."""
        now = time.time() if now is None else now
        out = {}
        for nid, b in self.beliefs.items():
            p = b.predicted(now, self.drift)
            if b.n_sessions and p.std_s <= self.apply_below:
                out[nid] = p.mean_s
        return out

    def observe(self, calibration: dict[str, Any], now: float | None = None) -> None:
        """Fold one session's per-node results in (NodeCalibration: total offset applied, its std error)."""
        now = time.time() if now is None else now
        for nid, c in calibration.items():
            b = self.beliefs.get(nid, ClockBelief(nid))
            self.beliefs[nid] = b.update(c.clock_offset_s, c.std_error_s, c.n_passes, now, self.drift)

    def save(self) -> None:
        if not self.path:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"drift_var_s2_per_h": self.drift,
                                   "nodes": [asdict(b) for b in sorted(self.beliefs.values(), key=lambda b: b.node_id)]}, indent=1))
        tmp.replace(self.path)

    def to_dict(self) -> dict[str, Any]:
        return {nid: {**asdict(b), "std_s": round(b.std_s, 4)} for nid, b in self.beliefs.items()}
