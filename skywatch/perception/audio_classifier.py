"""Audio class: jet / prop / helicopter / drone, plus bird / wind / road.

It identifies a CLASS of source, never an individual airframe.

Backends:
* PannsClassifier: PANNs CNN14 pretrained on AudioSet (pip install skywatch[audio]).
  AudioSet labels are mapped to our classes. AudioSet has no "drone" label, so drone
  scores come from proxies (buzz/insect/power tool) and need fine-tuning on real drone
  recordings before they mean much.
* classify_bands: a crude spectral heuristic over 8 octave bands, used when PANNs is
  not installed or a node only sends band energies. Treat its output as weak evidence.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from functools import lru_cache

import numpy as np

from ..models import ALL_CLASSES

BAND_EDGES_HZ = [20, 63, 125, 250, 500, 1000, 2000, 4000, 8000]  # 8 bands


def band_energies_db(x: np.ndarray, sr: int) -> list[float]:
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    freqs = np.fft.rfftfreq(len(x), 1 / sr)
    out = []
    for lo, hi in zip(BAND_EDGES_HZ, BAND_EDGES_HZ[1:]):
        m = (freqs >= lo) & (freqs < hi)
        out.append(float(10 * np.log10(spec[m].sum() + 1e-12)) if m.any() else -120.0)
    return out


def _softmax(scores: dict[str, float], temp: float = 1.0) -> dict[str, float]:
    m = max(scores.values())
    e = {k: math.exp((v - m) / temp) for k, v in scores.items()}
    z = sum(e.values())
    return {k: round(v / z, 4) for k, v in e.items()}


def classify_bands(band_db: Sequence[float]) -> dict[str, float]:
    """Heuristic class probabilities from 8 octave-band levels (dB, any reference)."""
    b = np.asarray(band_db, dtype=float)
    r = b - b.mean()  # spectral shape only
    low, lowmid, mid, high = r[0:2].mean(), r[2:4].mean(), r[4:6].mean(), r[6:8].mean()
    peakiness = float(r.max() - np.sort(r)[-2])  # one dominant band -> tonal/narrow source
    scores = {
        "wind": 1.6 * r[0] - 0.8 * mid - 0.8 * high,
        "jet": 0.9 * low + 0.9 * lowmid - 0.5 * high,
        "helicopter": 1.1 * low + 0.6 * lowmid - 0.4 * mid + 0.2 * peakiness,
        "prop": 0.4 * low + 1.1 * lowmid + 0.5 * mid - 0.6 * high,
        "road": 1.0 * mid + 0.4 * lowmid - 0.5 * low,
        "drone": 1.2 * high + 0.4 * mid - 0.6 * low + 0.3 * peakiness,
        "bird": 1.3 * r[7] + 0.6 * peakiness - 0.8 * low - 0.4 * lowmid,
    }
    return _softmax(scores, temp=6.0)


# AudioSet label -> our class (weights for fuzzy proxies)
AUDIOSET_MAP = {
    "jet": {"Jet engine": 1.0, "Aircraft": 0.5, "Fixed-wing aircraft, airplane": 0.5, "Aircraft engine": 0.4},
    "prop": {"Propeller, airscrew": 1.0, "Aircraft engine": 0.5, "Fixed-wing aircraft, airplane": 0.4, "Aircraft": 0.3},
    "helicopter": {"Helicopter": 1.0},
    "drone": {"Buzz": 0.6, "Insect": 0.4, "Mosquito": 0.5, "Fly, housefly": 0.4, "Power tool": 0.3, "Electric shaver, electric razor": 0.3},
    "bird": {"Bird": 1.0, "Bird vocalization, bird call, bird song": 1.0, "Chirp, tweet": 0.8, "Crow": 0.7, "Pigeon, dove": 0.7},
    "wind": {"Wind": 1.0, "Wind noise (microphone)": 1.0, "Rustling leaves": 0.6},
    "road": {"Traffic noise, roadway noise": 1.0, "Vehicle": 0.6, "Car": 0.8, "Truck": 0.8, "Motorcycle": 0.8, "Car passing by": 0.9},
}


@lru_cache(maxsize=1)
def _panns():
    try:
        from panns_inference import AudioTagging, labels
    except ImportError as e:
        raise RuntimeError("PANNs not installed: pip install 'skywatch[audio]'") from e
    return AudioTagging(checkpoint_path=None, device="cpu"), list(labels)


def classify_clip(x: np.ndarray, sr: int, backend: str = "auto") -> tuple[dict[str, float], str]:
    """Classify a mono float clip. Returns (probs, backend_used).

    A trained linear probe ($SKYWATCH_AUDIO_PROBE, default data/models/audio_probe.json; see
    perception/probe.py) is preferred when present and its features can be computed."""
    if backend in ("auto", "probe"):
        import os
        from pathlib import Path
        path = Path(os.environ.get("SKYWATCH_AUDIO_PROBE", "data/models/audio_probe.json"))
        if path.exists():
            from .probe import LinearProbe
            try:
                pr = LinearProbe.load(path)
                return pr.classify(x, sr), f"probe:{pr.kind}"
            except RuntimeError:   # e.g. a PANNs-feature probe without PANNs installed
                if backend == "probe":
                    raise
        elif backend == "probe":
            raise RuntimeError(f"no trained probe at {path}: run skywatch train-probe")
    if backend in ("auto", "panns"):
        try:
            model, labels = _panns()
            if sr != 32000:
                n = int(len(x) * 32000 / sr)
                x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x)
            clip, _ = model.inference(x[None, :].astype(np.float32))
            p = dict(zip(labels, clip[0]))
            scores = {c: sum(w * float(p.get(lbl, 0.0)) for lbl, w in m.items()) for c, m in AUDIOSET_MAP.items()}
            z = sum(scores.values()) + 1e-9
            return {c: round(scores.get(c, 0.0) / z, 4) for c in ALL_CLASSES}, "panns-cnn14"
        except RuntimeError:
            if backend == "panns":
                raise
    return classify_bands(band_energies_db(x, sr)), "band-heuristic"
