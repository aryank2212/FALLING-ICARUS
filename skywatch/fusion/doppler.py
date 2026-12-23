"""Doppler-shift cue for speed and class (#12).

A source passing a microphone sounds higher while it approaches and lower as it recedes. For a
moving source and a still listener ``f_obs = f0 * c / (c + dR/dt)``, so the ratio of the dominant
frequency a few seconds before the loudness peak to a few seconds after,

    r = f_before / f_after = (c + dR/dt|after) / (c + dR/dt|before),

depends only on the source's speed and the pass geometry, not on what it is. It is a strong,
cheap discriminator: a 10 m/s drone gives r ~ 1.03-1.06, a helicopter at 50 m/s close by ~1.3, a
jet at altitude a few km away often under 1.1 because its range rate is small.

* :func:`predicted_ratio`: r for a candidate ADS-B track at a node (matcher likelihood term)
* :func:`min_speed` : a lower bound on the source speed from r alone (useful for unknowns)
* :func:`measure_ratio`: r from audio, dominant spectral peak before vs. after the peak
"""

from __future__ import annotations

import math

import numpy as np

from ..models import Station, Track

WINDOW_S = 8.0   # seconds before / after the loudness peak the ratio is measured over


def range_rate(track: Track, st: Station, t: float, h: float = 1.0) -> float | None:
    a, b = track.slant_range_m(t - h, st), track.slant_range_m(t + h, st)
    if a is None or b is None:
        return None
    return (b - a) / (2 * h)


def predicted_ratio(track: Track, st: Station, t_emit_peak: float, c: float, window_s: float = WINDOW_S) -> float | None:
    """f_before / f_after for sound emitted ``window_s`` either side of the peak emission time."""
    before, after = range_rate(track, st, t_emit_peak - window_s), range_rate(track, st, t_emit_peak + window_s)
    if before is None or after is None or c + before <= 0 or c + after <= 0:
        return None   # a position jump (spoofing) can imply a source faster than sound
    return (c + after) / (c + before)


def min_speed(ratio: float, c: float = 340.0) -> float:
    """Slowest source consistent with ``ratio`` (head-on pass: |dR/dt| = v on both sides)."""
    r = max(ratio, 1.0)
    return c * (r - 1) / (r + 1)


def _peak_hz(x: np.ndarray, sr: int, lo: float = 60.0, hi: float = 4000.0) -> tuple[float, float] | None:
    if len(x) < sr // 4:
        return None
    win = x * np.hanning(len(x))
    spec = np.abs(np.fft.rfft(win))
    f = np.fft.rfftfreq(len(x), 1 / sr)
    band = (f >= lo) & (f <= hi)
    if not band.any():
        return None
    k = int(np.argmax(np.where(band, spec, 0)))
    if 0 < k < len(spec) - 1:   # parabolic interpolation for sub-bin precision
        a, b, cc = np.log(spec[k - 1:k + 2] + 1e-12)
        k_f = k + 0.5 * (a - cc) / (a - 2 * b + cc) if (a - 2 * b + cc) else float(k)
    else:
        k_f = float(k)
    prominence = float(spec[k] / (np.median(spec[band]) + 1e-12))
    return float(k_f * sr / len(x)), prominence


def measure_ratio(x: np.ndarray, sr: int, peak_index: int, window_s: float = WINDOW_S, span_s: float = 2.0,
                  min_prominence: float = 8.0) -> float | None:
    """Dominant-tone ratio around ``peak_index`` (sample). None when there is no clear tone."""
    w, s = int(window_s * sr), int(span_s * sr)
    i0, i1 = peak_index - w - s // 2, peak_index + w - s // 2
    if i0 < 0 or i1 + s > len(x):
        return None
    a, b = _peak_hz(x[i0:i0 + s], sr), _peak_hz(x[i1:i1 + s], sr)
    if not a or not b or min(a[1], b[1]) < min_prominence:
        return None
    r = a[0] / b[0]
    return round(r, 4) if 0.95 <= r <= 2.0 else None


def ll_ratio(observed: float, predicted: float, sigma_rel: float) -> float:
    """Gaussian log-likelihood in log-ratio space."""
    d = math.log(observed) - math.log(predicted)
    s = max(sigma_rel, 1e-3)
    return -0.5 * (d / s) ** 2 - math.log(s * math.sqrt(2 * math.pi))


NULL_LOG_RATIO_RANGE = 0.5   # an unexplained source: log(r) uniform over [0, 0.5] (speeds up to ~80 m/s close by)
