"""Compute gating: run the expensive visual detectors only when something is
likely overhead (an acoustic event, or an ADS-B aircraft predicted in view)."""

from __future__ import annotations

from dataclasses import dataclass

from ..models import AcousticEvent, Station, Track


@dataclass
class TriggerPolicy:
    min_p_aircraft: float = 0.5
    adsb_radius_m: float = 5000.0
    cooldown_s: float = 10.0


def should_run_vision(t: float, st: Station, events: list[AcousticEvent], tracks: list[Track],
                      policy: TriggerPolicy | None = None, last_run_t: float | None = None) -> tuple[bool, str]:
    policy = policy or TriggerPolicy()
    if last_run_t is not None and t - last_run_t < policy.cooldown_s:
        return False, "cooldown"
    for e in events:
        if e.node_id == st.node_id and abs(e.t_obs - t) <= 5 and e.p_aircraft >= policy.min_p_aircraft:
            return True, f"acoustic event {e.event_id}"
    for tr in tracks:
        r = tr.slant_range_m(t, st)
        if r is not None and r <= policy.adsb_radius_m:
            return True, f"ADS-B {tr.icao24} at {r / 1000:.1f} km"
    return False, "nothing nearby"
