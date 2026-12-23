"""Extract acoustic events from a recording (phone, ESP32 dump, or field recorder).

Loudness envelope (0.5 s frames, 2 s smoothing) -> loudness peaks that stand out from
the dips separating them from louder neighbours by >= min_prominence_db (topographic
prominence) and sit >= threshold_db above the background floor (10th percentile over
10 minutes) -> one event per peak, lasting while the level stays within half the
prominence of the peak, timed at the middle of its top peak_region_db, and classified on a
clip around the peak.

Why peaks and not "segments above a rolling median": an aircraft pass is a slow swell.
A jet at a few km is within 6 dB of its peak for a minute or more, so a 60 s rolling
median rises with the aircraft itself and the pass never clears the threshold; and in
busy airspace the passes overlap, so a fixed floor would merge them into one long
segment. Prominence finds each swell, and the dip between two passes separates them.

Timing matters: t0 must be the true UTC start of the recording (from the phone's
NTP-synced clock or the /node page), or self-calibration has to absorb the offset.
"""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

from ..fusion.doppler import measure_ratio
from ..models import AcousticEvent
from ..perception.audio_classifier import classify_clip


def read_wav(path: str | Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as w:
        sr, n, ch, sw = w.getframerate(), w.getnframes(), w.getnchannels(), w.getsampwidth()
        raw = w.readframes(n)
    if sw != 2:
        raise ValueError("only 16-bit PCM WAV is supported (convert with: ffmpeg -i in -ac 1 -ar 16000 -sample_fmt s16 out.wav)")
    x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    return x, sr


def _moving_mean(a: np.ndarray, k: int) -> np.ndarray:
    if k <= 1:
        return a
    k |= 1
    c = np.cumsum(np.insert(np.pad(a, (k // 2, k // 2), mode="edge"), 0, 0.0))
    return (c[k:] - c[:-k]) / k


def background_floor(level: np.ndarray, k: int, q: float) -> np.ndarray:
    """Rolling q-th percentile of level over k frames, evaluated every ~k/20 frames and interpolated
    (the background moves slowly; this keeps a day-long recording cheap)."""
    n = len(level)
    k = max(3, k | 1)
    step = max(1, k // 20)
    centres = np.arange(0, n, step)
    pad = np.pad(level, (k // 2, k // 2), mode="edge")
    vals = np.array([np.percentile(pad[c:c + k], q) for c in centres])
    return np.interp(np.arange(n), centres, vals)


def find_peaks(level: np.ndarray, gate: np.ndarray, min_prominence: float, search: int) -> list[tuple[int, float, int, int]]:
    """Local maxima of level where gate is true, with prominence >= min_prominence.
    Returns (index, prominence, left, right) with [left, right] the half-prominence extent.
    Prominence is looked for within +-search frames (a longer swell is not one event)."""
    n = len(level)
    d = np.diff(level)
    cand = np.nonzero(np.r_[True, d > 0] & np.r_[d <= 0, True] & gate)[0]
    out = []
    for i in cand:
        lo, hi = max(0, i - search), min(n, i + search + 1)
        v = level[i]
        left_hi = np.nonzero(level[lo:i] > v)[0]
        lb = lo + left_hi[-1] + 1 if len(left_hi) else lo
        right_hi = np.nonzero(level[i + 1:hi] > v)[0]
        rb = i + 1 + right_hi[0] if len(right_hi) else hi
        prom = v - max(level[lb:i + 1].min(), level[i:rb].min())
        if prom < min_prominence:
            continue
        inside = level[lb:rb] >= v - prom / 2
        left = i
        while left > lb and inside[left - 1 - lb]:
            left -= 1
        right = i
        while right < rb - 1 and inside[right + 1 - lb]:
            right += 1
        out.append((int(i), float(prom), left, right))
    return out


def extract_events(x: np.ndarray, sr: int, node_id: str, t0: float, frame_s: float = 0.5,
                   floor_window_s: float = 600.0, threshold_db: float = 6.0, min_duration_s: float = 3.0,
                   clip_s: float = 10.0, backend: str = "auto", floor_percentile: float = 10.0,
                   smooth_s: float = 2.0, max_event_s: float = 600.0, min_prominence_db: float = 3.0,
                   peak_region_db: float = 1.0) -> list[AcousticEvent]:
    hop = int(frame_s * sr)
    n = len(x) // hop
    if n < 4:
        return []
    frames = x[: n * hop].reshape(n, hop).astype(np.float64)
    power = (frames ** 2).mean(axis=1)
    level = 10 * np.log10(_moving_mean(power, int(round(smooth_s / frame_s))) + 1e-18)
    floor = background_floor(level, int(floor_window_s / frame_s), floor_percentile)
    peaks = find_peaks(level, level - floor >= threshold_db, min_prominence_db, int(max_event_s / frame_s))
    events = []
    for count, (pk, _prom, left, right) in enumerate(p for p in peaks if (p[3] - p[2] + 1) * frame_s >= min_duration_s):
        # time the event at the middle of its loudest part (within peak_region_db of the peak):
        # the top of a distant pass is flat, and its single loudest frame is mostly chance
        lo, hi = pk, pk
        while lo > left and level[lo - 1] >= level[pk] - peak_region_db:
            lo -= 1
        while hi < right and level[hi + 1] >= level[pk] - peak_region_db:
            hi += 1
        t_peak = t0 + ((lo + hi) / 2 + 0.5) * frame_s
        c0 = max(0, int((pk * frame_s - clip_s / 2) * sr))
        clip = x[c0:c0 + int(clip_s * sr)]
        probs, _used = classify_clip(clip, sr, backend)
        ev = AcousticEvent(f"{node_id}-rec-{count + 1:04d}", node_id, round(t_peak, 2), probs,
                           snr_db=round(float(level[pk] - floor[pk]), 1),
                           duration_s=round((right - left + 1) * frame_s, 1))
        ev.doppler_ratio = measure_ratio(x, sr, int((t_peak - t0) * sr))   # None when there is no clear tone
        events.append(ev)
    return events
