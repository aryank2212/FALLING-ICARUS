"""Extract acoustic events from a recording (phone, ESP32 dump, or field recorder).

Loudness envelope -> adaptive noise floor (rolling median) -> segments that stay
>= threshold dB above the floor for >= min_duration -> one event per segment,
timed at its loudness peak, classified on a clip around the peak.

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


def extract_events(x: np.ndarray, sr: int, node_id: str, t0: float, frame_s: float = 0.5,
                   floor_window_s: float = 60.0, threshold_db: float = 6.0, min_duration_s: float = 3.0,
                   clip_s: float = 10.0, backend: str = "auto") -> list[AcousticEvent]:
    hop = int(frame_s * sr)
    n = len(x) // hop
    if n < 4:
        return []
    frames = x[: n * hop].reshape(n, hop)
    level = 20 * np.log10(np.sqrt((frames ** 2).mean(axis=1)) + 1e-9)
    k = max(3, int(floor_window_s / frame_s) | 1)
    pad = np.pad(level, (k // 2, k // 2), mode="edge")
    floor = np.array([np.median(pad[i:i + k]) for i in range(n)])
    above = level - floor >= threshold_db
    events, i, count = [], 0, 0
    while i < n:
        if not above[i]:
            i += 1
            continue
        j = i
        while j < n and above[j]:
            j += 1
        if (j - i) * frame_s >= min_duration_s:
            pk = i + int(np.argmax(level[i:j]))
            t_peak = t0 + (pk + 0.5) * frame_s
            c0 = max(0, int((pk * frame_s - clip_s / 2) * sr))
            clip = x[c0:c0 + int(clip_s * sr)]
            probs, used = classify_clip(clip, sr, backend)
            count += 1
            ev = AcousticEvent(f"{node_id}-rec-{count:04d}", node_id, round(t_peak, 2), probs,
                               snr_db=round(float(level[pk] - floor[pk]), 1), duration_s=round((j - i) * frame_s, 1))
            ev.doppler_ratio = measure_ratio(x, sr, pk * hop + hop // 2)   # None when there is no clear tone
            events.append(ev)
        i = j
    return events
