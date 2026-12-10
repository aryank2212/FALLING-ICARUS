"""Self-calibration (bold extension #5).

Known ADS-B passes are free ground truth. For confident matches, the time
residual (observed peak minus predicted peak) is the node's clock offset plus
peak-picking noise. We take an inverse-variance weighted mean (each match
carries its own timing sigma, which grows with range), estimate its standard
error from the observed scatter, and only apply the correction when it is
statistically significant, so a handful of noisy passes cannot drag a good clock off.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

from .matcher import MatchResult


@dataclass
class NodeCalibration:
    node_id: str
    n_passes: int
    clock_offset_s: float
    std_error_s: float
    residual_spread_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def estimate_offsets(results: list[MatchResult], min_confidence: float = 0.85, min_passes: int = 5,
                     max_range_m: float = 10_000.0, significance: float = 2.0,
                     outlier_sigma: float = 3.0) -> dict[str, NodeCalibration]:
    """Return offset *corrections* for nodes where the correction is significant."""
    per_node: dict[str, list[tuple[float, float]]] = {}
    for r in results:
        if r.status == "matched" and r.confidence >= min_confidence and r.candidates:
            c = r.candidates[0]
            if c.cpa_range_m <= max_range_m:
                per_node.setdefault(r.node_id, []).append((c.dt_s, c.sigma_t_s))
    out = {}
    for node, res in per_node.items():
        # reject gross outliers (likely wrong matches) relative to their own sigma
        res = [(dt, s) for dt, s in res if abs(dt) <= outlier_sigma * s]
        if len(res) < min_passes:
            continue
        w = [1.0 / (s * s) for _, s in res]
        mean = sum(wi * dt for wi, (dt, _) in zip(w, res)) / sum(w)
        spread = math.sqrt(sum((dt - mean) ** 2 for dt, _ in res) / max(len(res) - 1, 1))
        # Standard error from the observed scatter (the model sigma is a deliberately
        # generous matching tolerance, not the real peak-timing noise). Floor at 50 ms.
        # With few passes the scatter itself is unreliable: never claim less than half the model sigma.
        if len(res) < 5:
            spread = max(spread, 0.5 * sorted(s for _, s in res)[len(res) // 2])
        se = max(spread / math.sqrt(len(res)), 0.05)
        if abs(mean) >= significance * se:
            out[node] = NodeCalibration(node, len(res), round(mean, 3), round(se, 3), round(spread, 3))
    return out
