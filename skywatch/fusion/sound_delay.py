"""Back-correct sound travel delay.

Sound heard at time t_obs left the aircraft at an earlier emission time t_e
satisfying  t_e + R(t_e) / c = t_obs. A jet at 10 km slant range is heard
~29 s late, by which time it has moved ~7 km, so matching on t_obs alone
puts the aircraft in the wrong place. We solve for t_e by fixed-point
iteration (converges fast because aircraft speed << c).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from ..geo import speed_of_sound
from ..models import Station, Track


@dataclass
class Emission:
    t_emit: float
    slant_range_m: float
    delay_s: float


def effective_c(temp_c: float = 15.0, wind_speed_mps: float = 0.0, wind_from_deg: float = 0.0,
                source_bearing_deg: float | None = None) -> float:
    """Speed of sound along the source->station path, including the wind component.
    Wind 'from' bearing is meteorological convention (direction the wind blows from)."""
    c = speed_of_sound(temp_c)
    if source_bearing_deg is None or wind_speed_mps == 0:
        return c
    # Sound travels from source toward station, i.e. along bearing (source_bearing + 180).
    travel_dir = (source_bearing_deg + 180.0) % 360.0
    wind_to = (wind_from_deg + 180.0) % 360.0
    return c + wind_speed_mps * math.cos(math.radians(travel_dir - wind_to))


def emission_time(track: Track, station: Station, t_obs: float, c: float = 343.0,
                  iters: int = 8, tol: float = 1e-3) -> Emission | None:
    t_e = t_obs
    r = None
    for _ in range(iters):
        r = track.slant_range_m(t_e, station)
        if r is None:
            return None
        t_new = t_obs - r / c
        if abs(t_new - t_e) < tol:
            t_e = t_new
            break
        t_e = t_new
    r = track.slant_range_m(t_e, station)
    if r is None:
        return None
    return Emission(t_e, r, t_obs - t_e)


@dataclass
class ClosestApproach:
    t_cpa: float          # emission time of closest approach
    range_m: float
    t_heard: float        # when the CPA sound reaches the station (predicted loudness peak)


PASS_RISE = 1.25   # the range must grow by this factor before the next minimum counts as a new pass


def approaches(track: Track, station: Station, c: float = 343.0, t_min: float | None = None,
               t_max: float | None = None, step_s: float = 2.0) -> list[ClosestApproach]:
    """Every pass of the station inside the window, in time order: one for a straight flight, several
    for a helicopter that circles. Coarse scan + golden-section refine per pass.

    Approximation: the received loudness peak is close to the CPA emission
    plus travel time. It is exact for a constant-level source in still air and
    ignores directivity and ground effects, which go into the timing sigma.
    """
    if not track.points:
        return []
    lo = max(track.t_start, t_min if t_min is not None else track.t_start)
    hi = min(track.t_end, t_max if t_max is not None else track.t_end)
    if hi < lo:
        return []
    minima: list[tuple[float, float]] = []          # (t, range) of finished passes
    best_t, best_r, top_r, closing = lo, float("inf"), 0.0, True
    t = lo
    while t <= hi:
        r = track.slant_range_m(t, station)
        if r is not None:
            if closing:
                if r < best_r:
                    best_t, best_r = t, r
                elif r > best_r * PASS_RISE:        # clearly flying away: this pass is over
                    minima.append((best_t, best_r))
                    closing, top_r = False, r
            elif r > top_r:
                top_r = r
            elif r * PASS_RISE < top_r:             # clearly coming back
                closing, best_t, best_r = True, t, r
        t += step_s
    if closing:
        minima.append((best_t, best_r))
    return [_refine(track, station, c, m_t, m_r, lo, hi, step_s) for m_t, m_r in minima]


def _refine(track: Track, station: Station, c: float, best_t: float, best_r: float, lo: float, hi: float,
            step_s: float) -> ClosestApproach:
    a, b = max(lo, best_t - step_s), min(hi, best_t + step_s)
    g = (math.sqrt(5) - 1) / 2
    for _ in range(30):
        c1, c2 = b - g * (b - a), a + g * (b - a)
        if (track.slant_range_m(c1, station) or 1e12) < (track.slant_range_m(c2, station) or 1e12):
            b = c2
        else:
            a = c1
    t_cpa = (a + b) / 2
    r = track.slant_range_m(t_cpa, station) or best_r
    return ClosestApproach(t_cpa, r, t_cpa + r / c)


def closest_approach(track: Track, station: Station, c: float = 343.0,
                     t_min: float | None = None, t_max: float | None = None,
                     step_s: float = 2.0) -> ClosestApproach | None:
    """The closest of all passes in the window."""
    return min(approaches(track, station, c, t_min, t_max, step_s), key=lambda a: a.range_m, default=None)
