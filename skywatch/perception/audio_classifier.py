"""Audio class: jet / prop / helicopter / drone, plus bird / wind / road.

It identifies a CLASS of source, never an individual airframe.

Backends of classify_clip, in the order "auto" tries them:
* probe: a probe you trained yourself (`skywatch train-probe`), when its file exists.
* yamnet: the default. YAMNet embeddings (perception/yamnet.py) and a linear head trained on
  openly licensed real recordings (tools/train_audio.py; results in docs/audio-classifier.md).
  Both files ship with the package and run on OpenCV, so no extra is needed.
* bands: 8 octave-band levels and a logistic regression. What a node that only sends band
  energies gets. Weak evidence.

panns (CNN14, pip install skywatch[audio]) runs only when asked for by name: it maps AudioSet
labels to our classes by hand, and has not been measured on real recordings here.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from ..models import ALL_CLASSES

if TYPE_CHECKING:
    from .probe import LinearProbe

MODELS = Path(__file__).resolve().parent.parent / "data" / "models"

BAND_EDGES_HZ = [20, 63, 125, 250, 500, 1000, 2000, 4000, 8000]  # 8 bands


def band_energies_db(x: np.ndarray, sr: int) -> list[float]:
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    freqs = np.fft.rfftfreq(len(x), 1 / sr)
    out = []
    for lo, hi in zip(BAND_EDGES_HZ, BAND_EDGES_HZ[1:]):
        m = (freqs >= lo) & (freqs < hi)
        out.append(float(10 * np.log10(spec[m].sum() + 1e-12)) if m.any() else -120.0)
    return out


def classify_bands(band_db: Sequence[float]) -> dict[str, float]:
    """Class probabilities from 8 octave-band levels (dB, any reference; only the shape is used).

    A logistic regression trained on real recordings (tools/train_audio.py). Eight bands cannot tell
    these classes apart well, so its probabilities are deliberately flat: weak evidence, stated as such."""
    b = np.asarray(band_db, dtype=float)
    return _shipped("audio_bands.json").probs((b - b.mean())[None, :])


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


@lru_cache(maxsize=4)
def _shipped(name: str) -> LinearProbe:
    from .probe import LinearProbe
    return LinearProbe.load(MODELS / name)


def classify_clip(x: np.ndarray, sr: int, backend: str = "auto") -> tuple[dict[str, float], str]:
    """Classify a mono float clip. Returns (probs, backend_used).

    A trained linear probe ($SKYWATCH_AUDIO_PROBE, default data/models/audio_probe.json; see
    perception/probe.py) is preferred when present and its features can be computed; then the
    shipped YAMNet classifier."""
    if backend in ("auto", "probe"):
        import os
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
    if backend in ("auto", "yamnet"):
        return _shipped("audio_head.json").classify(x, sr), "yamnet"
    if backend == "panns":
        model, labels = _panns()
        if sr != 32000:
            n = int(len(x) * 32000 / sr)
            x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x)
        clip, _ = model.inference(x[None, :].astype(np.float32))
        p = dict(zip(labels, clip[0]))
        scores = {c: sum(w * float(p.get(lbl, 0.0)) for lbl, w in m.items()) for c, m in AUDIOSET_MAP.items()}
        z = sum(scores.values()) + 1e-9
        return {c: round(scores.get(c, 0.0) / z, 4) for c in ALL_CLASSES}, "panns-cnn14"
    return classify_bands(band_energies_db(x, sr)), "bands"
