"""Render a synthetic scenario to per-station audio (16-bit WAV), with ground truth.

`sim/synthetic.py` simulates *features* (class probabilities, peak times). This module
closes the loop down to sound: it renders what each station would actually record, so the
real ingest path (`extract-audio`: loudness envelope -> segments -> classifier) runs on the
same world the feature-level benchmark uses, and the two can be compared.

Physics, deliberately simple:
* every source has a class-specific spectrum (broadband shape plus tones/pulses);
* received level falls with spherical spreading (-6 dB per doubling of distance) plus a
  per-class broadband air absorption, from a source level set so a source is ~4 dB above
  the floor at the generator's TRUE_R50 range (so audibility matches the feature-level sim);
* sound arrives r / c after emission (c from the scenario's temperature and the surface wind
  along the path, as in the feature-level sim), and the recording is timestamped by the node's own clock (true offset kept, so calibration
  still has work to do);
* a pink background floor; the scenario's noise events (bird / wind / road) are rendered
  at their node, time, duration and SNR.
No Doppler, no ground effect, no frequency-dependent absorption (the spectrum does not
dull with range), no refraction by wind or temperature gradients. Treat class accuracy on this audio
as a plumbing check: the sound models are hand-made, so the band heuristic scoring well
or badly on them says little about real recordings. Detection and timing are what this
render is for.

Ground truth for an extracted event is the source that dominates the received level at
that station around the event's peak; a detection with no source above the floor is
labelled ``noise:background``.
"""

from __future__ import annotations

import math
import wave
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..fusion.sound_delay import effective_c
from ..geo import bearing_deg, haversine_m
from ..models import AcousticEvent, Station, Track
from .synthetic import TRUE_R50, Scenario

SR = 16_000
FLOOR_DBFS = -50.0          # background RMS level
R50_MARGIN_DB = 4.0          # source level at TRUE_R50 above the floor
MARGIN_S = 300.0             # recording runs this long past the scenario end
ENV_STEP_S = 0.1             # resolution of the level envelopes (labelling and rendering)
MIX_BELOW_FLOOR_DB = 15.0    # a source this far under the floor adds < 0.14 dB: not rendered
FLOOR_BLOCK = 1 << 22        # background noise loop, ~262 s (longer than the extractor's 60 s floor window)
# broadband air absorption, dB/km, for each class's dominant band (ISO 9613-1, ~10 C, 70 % RH)
ABSORPTION_DB_PER_KM = {"jet": 1.0, "prop": 1.5, "helicopter": 0.7, "drone": 8.0}
REGISTRY_CLASS = {"A320 (SYNTHETIC)": "jet", "C172/ATR72 (SYNTHETIC)": "prop", "EC135 (SYNTHETIC)": "helicopter"}


@dataclass
class Source:
    """One sound source as heard by one station."""
    truth: str                 # adsb:<icao>:<cls> | unknown:<cls>:<id> | noise:<kind>:<id>
    cls: str
    t: np.ndarray              # node-local receive times (s since recording start), ENV_STEP_S grid
    level_db: np.ndarray       # received level, dBFS


@dataclass
class StationAudio:
    station: Station
    wav: Path
    t0_local: float            # node-local unix time of sample 0
    sources: list[Source] = field(default_factory=list)


def _path_speed(sc: Scenario, source_bearing_deg: float) -> float:
    """Speed of sound to the station from a source at that bearing, in the scenario's true weather."""
    wx = sc.context.get("weather", {})
    return effective_c(float(wx.get("temp_c", 15.0)), float(wx.get("wind_speed_mps", 0.0)),
                       float(wx.get("wind_from_deg", 0.0)), source_bearing_deg)


def _track_class(sc: Scenario, tr: Track, hidden: bool) -> str | None:
    if hidden:
        return "drone" if tr.icao24.startswith("drone") else "helicopter"
    reg = sc.context.get("registry", {}).get(tr.icao24)
    return REGISTRY_CLASS.get(reg["type"]) if reg else None


def received_level_db(cls: str, r_m: np.ndarray) -> np.ndarray:
    """Received level (dBFS) at range r_m, calibrated to FLOOR + R50_MARGIN_DB at TRUE_R50."""
    def loss(r: np.ndarray | float) -> np.ndarray:
        return 20 * np.log10(np.asarray(r) / 100.0) + ABSORPTION_DB_PER_KM[cls] * (np.asarray(r) - 100.0) / 1000.0
    return FLOOR_DBFS + R50_MARGIN_DB + loss(TRUE_R50[cls]) - loss(r_m)


def _track_envelope(sc: Scenario, tr: Track, st: Station, cls: str, n_env: int) -> np.ndarray | None:
    """Received level (dBFS) on the envelope grid (seconds since the recording started, at true
    t0), or None if the source never comes within 20 dB of the floor. The sound comes from where
    the aircraft really is, so spoofed ADS-B points are replaced by their true positions."""
    real = {round(t, 1): (la, lo) for t, la, lo in sc.true_positions.get(tr.icao24, [])}
    te = np.array([p.t for p in tr.points])
    pos = [real.get(round(p.t, 1), (p.lat, p.lon)) for p in tr.points]
    r = np.array([math.hypot(haversine_m(st.lat, st.lon, *ll), p.alt_m - st.alt_m) for p, ll in zip(tr.points, pos, strict=True)])
    c = np.array([_path_speed(sc, bearing_deg(st.lat, st.lon, *ll)) for ll in pos])
    r = np.maximum(r, 5.0)
    t_rx = te + r / c - sc.t0          # true arrival, seconds into the recording
    lvl = received_level_db(cls, r)
    if lvl.max() < FLOOR_DBFS - 20:
        return None
    grid = np.arange(n_env) * ENV_STEP_S
    return np.interp(grid, t_rx, lvl, left=-200.0, right=-200.0)


# ---------------------------------------------------------------- source signals
# Each source gets one periodic block (BLOCK samples, ~16 s) of its class signal, tiled over
# the time it is audible. Every component has a whole number of cycles per block (the
# shaped noise is circular by construction), so the tiling has no seams. The extractor
# and the classifier only look at 0.5 s levels and 10 s band energies, so a 16 s loop
# costs no realism there and keeps a one-hour render to seconds.

BLOCK = 1 << 18


def _cycles(f: float) -> float:
    """f rounded to a whole number of cycles per block."""
    return max(1, round(f * BLOCK / SR)) * SR / BLOCK


def _shaped_noise(rng: np.random.Generator, shape: Callable[[np.ndarray], np.ndarray], n: int = BLOCK) -> np.ndarray:
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / SR)
    spec *= shape(np.maximum(f, 1.0))
    x = np.fft.irfft(spec, n)
    return x / (np.sqrt(np.mean(x ** 2)) + 1e-12)


def _tones(f0: float, n_harm: int, decay_db: float, rng: np.random.Generator, jitter: float = 0.002) -> np.ndarray:
    t = np.arange(BLOCK) / SR
    f0 = _cycles(f0)
    wobble = 1 + jitter * np.sin(2 * np.pi * _cycles(rng.uniform(0.1, 0.3)) * t + rng.uniform(0, 2 * np.pi))  # rpm drift
    phase = 2 * np.pi * f0 * np.cumsum(wobble) / SR
    x = np.zeros(BLOCK)
    for k in range(1, n_harm + 1):
        if k * f0 >= SR / 2 - 200:
            break
        x += 10 ** (-decay_db * (k - 1) / 20) * np.sin(k * phase + rng.uniform(0, 2 * np.pi))
    return x / (np.sqrt(np.mean(x ** 2)) + 1e-12)


def _band(f: np.ndarray, lo: float, hi: float, slope_lo: float = 2.0, slope_hi: float = 2.0) -> np.ndarray:
    return 1 / (1 + (lo / f) ** slope_lo) / (1 + (f / hi) ** slope_hi)


def source_block(cls: str, rng: np.random.Generator) -> np.ndarray:
    """One seamless, unit-RMS block of a class signal (BLOCK samples at SR)."""
    t = np.arange(BLOCK) / SR
    if cls == "jet":
        x = _shaped_noise(rng, lambda f: _band(f, 50, 600, 2, 1.2))
    elif cls == "prop":
        x = 0.8 * _tones(rng.uniform(70, 110), 10, 3.0, rng) + 0.6 * _shaped_noise(rng, lambda f: _band(f, 80, 1200, 2, 2))
    elif cls == "helicopter":
        slap = np.maximum(0, np.sin(2 * np.pi * _cycles(rng.uniform(17, 23)) * t)) ** 12  # main-rotor blade passage
        x = slap * _shaped_noise(rng, lambda f: _band(f, 30, 400, 2, 2))
        x = x / (np.sqrt(np.mean(x ** 2)) + 1e-12) + 0.4 * _tones(rng.uniform(90, 120), 6, 4.0, rng)
    elif cls == "drone":
        x = _tones(rng.uniform(150, 260), 30, 0.6, rng, jitter=0.01) + 0.5 * _shaped_noise(rng, lambda f: _band(f, 800, 6000, 2, 2))
    elif cls == "bird":
        x = np.zeros(BLOCK)
        k = int(rng.uniform(0, 0.5) * SR)
        while k < BLOCK:
            seg = min(int(rng.uniform(0.08, 0.3) * SR), BLOCK - k)
            f0, f1 = rng.uniform(2500, 5500), rng.uniform(2500, 6500)
            fr = f0 + (f1 - f0) * np.arange(seg) / max(seg - 1, 1)
            x[k:k + seg] += np.sin(2 * np.pi * np.cumsum(fr) / SR) * np.hanning(seg)
            k += seg + int(rng.uniform(0.1, 0.6) * SR)
    elif cls == "wind":
        gust = 1 + 0.6 * np.sin(2 * np.pi * _cycles(rng.uniform(0.1, 0.4)) * t + rng.uniform(0, 2 * np.pi))
        x = _shaped_noise(rng, lambda f: _band(f, 5, 90, 1, 3)) * gust
    elif cls == "road":
        x = _shaped_noise(rng, lambda f: _band(f, 300, 2200, 2, 3))
    else:
        raise ValueError(f"no sound model for class {cls!r}")
    return (x / (np.sqrt(np.mean(x ** 2)) + 1e-12)).astype(np.float32)


def _tile(block: np.ndarray, n: int, start: int) -> np.ndarray:
    reps = (start + n) // len(block) + 1
    return np.tile(block, reps)[start:start + n]


# ---------------------------------------------------------------- rendering

def render(sc: Scenario, out_dir: str | Path, seed: int | None = None) -> list[StationAudio]:
    """Write one WAV per station into out_dir and return what was rendered into each."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(sc.seed if seed is None else seed)
    dur = sc.duration_s + MARGIN_S
    n = int(dur * SR)
    n_env = int(dur / ENV_STEP_S) + 1
    noise = [e for e in sc.events if e.truth and e.truth.startswith("noise:")]
    rendered = []
    for st in sc.stations:
        off = sc.true_clock_offsets.get(st.node_id, 0.0)
        t_rec0 = sc.t0 + off          # recorder started at true t0, stamps with its own clock
        sa = StationAudio(st, out / f"{st.node_id}.wav", t_rec0)
        pink = _shaped_noise(rng, lambda f: 1 / np.sqrt(f), FLOOR_BLOCK).astype(np.float32)
        x = np.float32(10 ** (FLOOR_DBFS / 20)) * _tile(pink, n, 0)
        objects = [(tr, False) for tr in sc.tracks] + [(tr, True) for tr in sc.hidden_tracks]
        for tr, hidden in objects:
            cls = _track_class(sc, tr, hidden)
            if cls is None:
                continue
            env = _track_envelope(sc, tr, st, cls, n_env)
            if env is None:
                continue
            truth = f"unknown:{cls}:{tr.icao24}" if hidden else f"adsb:{tr.icao24}:{cls}"
            sa.sources.append(Source(truth, cls, np.arange(n_env) * ENV_STEP_S, env))
            _mix(x, env, cls, rng)
        for e in noise:
            if e.node_id != st.node_id:
                continue
            kind = e.truth.split(":")[1]  # type: ignore[union-attr]
            mid, half = e.t_obs - t_rec0, e.duration_s / 2
            grid = np.arange(n_env) * ENV_STEP_S
            rise = np.clip(1 - np.abs(grid - mid) / max(half, 0.5), 0, 1)     # triangular swell
            env = np.where(rise > 0, FLOOR_DBFS + e.snr_db + 10 * np.log10(np.maximum(rise, 1e-6)), -200.0)
            sa.sources.append(Source(f"{e.truth}:{e.event_id}", kind, grid, env))  # id keeps each noise source apart
            _mix(x, env, kind, rng)
        write_wav(sa.wav, x)
        rendered.append(sa)
    return rendered


def _mix(x: np.ndarray, env_db: np.ndarray, cls: str, rng: np.random.Generator) -> None:
    on = np.nonzero(env_db > FLOOR_DBFS - MIX_BELOW_FLOOR_DB)[0]
    if not len(on):
        return
    i0, i1 = int(on[0] * ENV_STEP_S * SR), min(len(x), int((on[-1] + 1) * ENV_STEP_S * SR))
    if i1 - i0 < SR // 10:
        return
    sig = _tile(source_block(cls, rng), i1 - i0, int(rng.integers(BLOCK)))
    t = np.arange(i0, i1) / SR
    amp = np.power(10, np.interp(t, np.arange(len(env_db)) * ENV_STEP_S, env_db) / 20).astype(np.float32)
    x[i0:i1] += sig * amp


def write_wav(path: str | Path, x: np.ndarray) -> None:
    pcm = np.clip(np.round(x * 32767), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())


# ---------------------------------------------------------------- labelling

def label_events(events: list[AcousticEvent], sa: StationAudio, window_s: float = 2.0,
                 min_over_floor_db: float = 0.0) -> None:
    """Set each event's truth to the source loudest at the station at the event's peak
    (+- window_s, which covers the extractor's smoothing), or noise:background if no
    source there reaches the floor."""
    for e in events:
        tp = e.t_obs - sa.t0_local
        best, best_lvl = None, -1e9
        for s in sa.sources:
            m = (s.t >= tp - window_s) & (s.t <= tp + window_s)
            if not m.any():
                continue
            lvl = float(s.level_db[m].max())
            if lvl > best_lvl:
                best, best_lvl = s, lvl
        e.truth = best.truth if best is not None and best_lvl >= FLOOR_DBFS + min_over_floor_db else "noise:background"


def detection_summary(sa: StationAudio, events: list[AcousticEvent], audible_db: float = 4.0,
                      dominant_db: float = 6.0) -> dict[str, dict[str, int]]:
    """Source-level detection at one station, per class.

    audible:   the source's peak is >= audible_db above the background floor;
    dominant:  ... and >= dominant_db above everything else heard at that moment (other
               sources + floor): a loudness-based extractor can be expected to find it;
    detected:  some extracted event is labelled with this source.
    Also counts duplicate events (more than one for a source) and background detections.
    Call after label_events.
    """
    total = np.full_like(sa.sources[0].level_db, 10 ** (FLOOR_DBFS / 10)) if sa.sources else np.zeros(0)
    for s in sa.sources:
        total = total + 10 ** (s.level_db / 10)
    hits: dict[str, int] = {}
    for e in events:
        hits[e.truth or ""] = hits.get(e.truth or "", 0) + 1
    out: dict[str, dict[str, int]] = {}
    for s in sa.sources:
        pk = int(np.argmax(s.level_db))
        lvl = float(s.level_db[pk])
        if lvl < FLOOR_DBFS + audible_db:
            continue
        others = total[pk] - 10 ** (lvl / 10)
        dominant = lvl - 10 * math.log10(max(others, 1e-30)) >= dominant_db
        kind = "noise" if s.truth.startswith("noise:") else s.cls
        row = out.setdefault(kind, {"audible": 0, "dominant": 0, "detected": 0, "dominant_detected": 0})
        found = hits.get(s.truth, 0) > 0
        row["audible"] += 1
        row["dominant"] += dominant
        row["detected"] += found
        row["dominant_detected"] += dominant and found
    out["_events"] = {"total": len(events), "background": hits.get("noise:background", 0),
                      "duplicates": sum(v - 1 for k, v in hits.items() if v > 1 and k != "noise:background")}
    return out
