"""Audio classifier training: embedding + linear probe (#16), the evaluation harness (#22), and the
model the federated prototype (#49) trains.

Features (``kind``):

* ``panns_embedding``: the 2048-d CNN14 embedding (needs ``.[audio]``). The standard probe setup.
* ``panns_labels``: CNN14's 527 AudioSet scores. A probe on these *is* class-map tuning: it learns
  how AudioSet labels map to our classes from your recordings instead of the hand-written AUDIOSET_MAP.
* ``yamnet``: YAMNet's 1024-d embedding averaged over the clip, at a fixed loudness (no extra needed).
  What the shipped classifier uses, and the better choice for training on your own recordings.
* ``bands``: the shape of the 8 octave-band levels, the only thing some nodes send.
* ``spectral``: 16 cheap descriptors (8 octave-band shape values, centroid, spread, flatness, roll-off,
  zero-crossing rate, level modulation, two band slopes). Always available; what an ESP32 could send.

The probe is a multinomial logistic regression with L2, trained by full-batch gradient descent on
standardised features (numpy only). Saved as JSON; ``classify_clip`` uses it when a probe file is
present and its feature kind can be computed.
"""

from __future__ import annotations

import json
import math
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..models import ALL_CLASSES, NOISE_CLASSES
from .audio_classifier import BAND_EDGES_HZ, band_energies_db

DEFAULT_PATH = Path("data/models/audio_probe.json")
OTHER = "other"


def spectral_features(x: np.ndarray, sr: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if len(x) < sr // 4:
        x = np.pad(x, (0, sr // 4 - len(x)))
    bands = np.array(band_energies_db(x, sr))
    shape = bands - bands.mean()
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2 + 1e-12
    f = np.fft.rfftfreq(len(x), 1 / sr)
    p = spec / spec.sum()
    centroid = float((f * p).sum())
    spread = float(np.sqrt(((f - centroid) ** 2 * p).sum()))
    flatness = float(np.exp(np.mean(np.log(spec))) / np.mean(spec))
    rolloff = float(f[min(int(np.searchsorted(np.cumsum(p), 0.85)), len(f) - 1)])
    zcr = float(np.mean(np.abs(np.diff(np.sign(x))) > 0))
    hop = max(sr // 20, 1)
    frames = x[: len(x) // hop * hop].reshape(-1, hop)
    lv = 10 * np.log10((frames ** 2).mean(axis=1) + 1e-12)
    lo_slope = float(shape[3] - shape[0])
    hi_slope = float(shape[7] - shape[4])
    return np.concatenate([shape, [math.log1p(centroid), math.log1p(spread), flatness, math.log1p(rolloff), zcr,
                                   float(lv.std()), lo_slope, hi_slope]])


def features(x: np.ndarray, sr: int, kind: str = "spectral") -> np.ndarray:
    if kind == "spectral":
        return spectral_features(x, sr)
    if kind == "bands":
        b = np.array(band_energies_db(np.asarray(x, dtype=np.float64), sr))
        return b - b.mean()
    if kind == "yamnet":
        from .yamnet import embedding
        return embedding(x, sr)
    from .audio_classifier import _panns
    model, _ = _panns()
    if sr != 32000:
        n = int(len(x) * 32000 / sr)
        x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x)
    clip, emb = model.inference(np.asarray(x, dtype=np.float32)[None, :])
    return np.asarray(emb[0] if kind == "panns_embedding" else clip[0], dtype=np.float64)


@dataclass
class LinearProbe:
    classes: list[str]
    kind: str
    W: np.ndarray            # (n_features, n_classes)
    b: np.ndarray            # (n_classes,)
    mu: np.ndarray
    sd: np.ndarray

    @classmethod
    def init(cls, n_features: int, classes: list[str], kind: str) -> LinearProbe:
        return cls(list(classes), kind, np.zeros((n_features, len(classes))), np.zeros(len(classes)),
                   np.zeros(n_features), np.ones(n_features))

    def logits(self, X: np.ndarray) -> np.ndarray:
        return ((X - self.mu) / self.sd) @ self.W + self.b

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        z = self.logits(np.atleast_2d(X))
        z -= z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    def predict(self, X: np.ndarray) -> list[str]:
        return [self.classes[i] for i in self.predict_proba(X).argmax(axis=1)]

    def classify(self, x: np.ndarray, sr: int) -> dict[str, float]:
        return self.probs(features(x, sr, self.kind))

    def probs(self, X: np.ndarray) -> dict[str, float]:
        """Probabilities over ALL_CLASSES for one feature vector. A probe may have an extra OTHER class
        (rain, insects, machinery...); nothing downstream knows it, so its share is spread evenly over
        the non-aircraft classes: it still counts as "not an aircraft" and favours none of them."""
        raw = dict(zip(self.classes, self.predict_proba(X)[0]))
        other = float(raw.pop(OTHER, 0.0)) / len(NOISE_CLASSES)
        return {c: round(float(raw.get(c, 0.0)) + (other if c in NOISE_CLASSES else 0.0), 4) for c in ALL_CLASSES}

    def fit(self, X: np.ndarray, y: list[str], epochs: int = 400, lr: float = 0.5, l2: float = 1e-3,
            standardise: bool = True) -> LinearProbe:
        """Full-batch gradient descent from the current weights (so it also works as local training in FL)."""
        if standardise:
            self.mu, self.sd = X.mean(axis=0), X.std(axis=0) + 1e-6
        Y = np.zeros((len(y), len(self.classes)))
        for i, c in enumerate(y):
            Y[i, self.classes.index(c)] = 1.0
        Xs = (X - self.mu) / self.sd
        for _ in range(epochs):
            P = self.predict_proba(X)
            G = (P - Y) / len(y)
            self.W -= lr * (Xs.T @ G + l2 * self.W)
            self.b -= lr * G.sum(axis=0)
        return self

    def to_dict(self) -> dict[str, Any]:
        return {"classes": self.classes, "kind": self.kind, "W": self.W.tolist(), "b": self.b.tolist(),
                "mu": self.mu.tolist(), "sd": self.sd.tolist()}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> LinearProbe:
        return cls(d["classes"], d["kind"], np.array(d["W"]), np.array(d["b"]), np.array(d["mu"]), np.array(d["sd"]))

    def save(self, path: str | Path = DEFAULT_PATH) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict()))

    @classmethod
    def load(cls, path: str | Path = DEFAULT_PATH) -> LinearProbe:
        return cls.from_dict(json.loads(Path(path).read_text()))


# ------------------------------------------------------------------ data
def load_clips(root: str | Path, sr_target: int = 16000) -> list[tuple[np.ndarray, int, str, str]]:
    """``root/<class>/*.wav`` -> (samples, sr, class, file). Unknown class folders are skipped loudly."""
    from ..ingest.audio_events import read_wav
    out = []
    for d in sorted(Path(root).iterdir()):
        if not d.is_dir():
            continue
        if d.name not in ALL_CLASSES:
            print(f"skipping folder '{d.name}': not one of {ALL_CLASSES}")
            continue
        for f in sorted(d.glob("*.wav")):
            x, sr = read_wav(f)
            out.append((x, sr, d.name, str(f)))
    return out


def split(items: list[Any], labels: list[str], test_frac: float = 0.3, seed: int = 0) -> tuple[list[int], list[int]]:
    """Stratified split (by class), deterministic."""
    rng = random.Random(seed)
    tr, te = [], []
    by: dict[str, list[int]] = {}
    for i, c in enumerate(labels):
        by.setdefault(c, []).append(i)
    for idx in by.values():
        rng.shuffle(idx)
        k = max(1, round(len(idx) * test_frac)) if len(idx) > 1 else 0
        te += idx[:k]
        tr += idx[k:]
    return sorted(tr), sorted(te)


def report(y_true: list[str], y_pred: list[str]) -> dict[str, Any]:
    classes = sorted(set(y_true) | set(y_pred))
    per = {}
    for c in classes:
        tp = sum(t == c and p == c for t, p in zip(y_true, y_pred))
        fp = sum(t != c and p == c for t, p in zip(y_true, y_pred))
        fn = sum(t == c and p != c for t, p in zip(y_true, y_pred))
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        per[c] = {"precision": round(pr, 3), "recall": round(rc, 3), "support": tp + fn}
    acc = sum(t == p for t, p in zip(y_true, y_pred)) / len(y_true) if y_true else 0.0
    return {"accuracy": round(acc, 3), "n": len(y_true), "per_class": per,
            "confusion": dict(Counter(f"{t}->{p}" for t, p in zip(y_true, y_pred) if t != p))}


def synthetic_clip(cls: str, rng: np.random.Generator, sr: int = 16000, secs: float = 2.0) -> np.ndarray:
    """Crude stand-ins per class, for tests and demos only (no claim about real recordings)."""
    t = np.arange(int(sr * secs)) / sr
    n = rng.normal(size=len(t))
    if cls == "drone":
        f0 = rng.uniform(180, 260)
        x = sum(np.sin(2 * np.pi * f0 * k * t) / k for k in range(1, 12)) + 0.2 * n
    elif cls == "helicopter":
        x = (1 + np.sign(np.sin(2 * np.pi * rng.uniform(15, 25) * t))) * np.convolve(n, np.ones(40) / 40, "same") * 3
    elif cls == "jet":
        x = np.convolve(n, np.ones(8) / 8, "same") * 2 + 0.3 * n
    elif cls == "prop":
        f0 = rng.uniform(70, 110)
        x = sum(np.sin(2 * np.pi * f0 * k * t) / k ** 1.5 for k in range(1, 6)) + 0.3 * np.convolve(n, np.ones(4) / 4, "same")
    elif cls == "bird":
        f = rng.uniform(2500, 5000) + 800 * np.sin(2 * np.pi * rng.uniform(4, 9) * t)
        x = np.sin(2 * np.pi * np.cumsum(f) / sr) * (np.sin(2 * np.pi * 3 * t) > 0) + 0.05 * n
    elif cls == "wind":
        x = np.convolve(n, np.ones(200) / 200, "same") * 10 * (1 + 0.5 * np.sin(2 * np.pi * 0.5 * t))
    else:  # road
        x = np.convolve(n, np.ones(20) / 20, "same") * 3 + 0.4 * np.sin(2 * np.pi * rng.uniform(40, 60) * t)
    return (x / (np.abs(x).max() + 1e-9) * rng.uniform(0.2, 0.9)).astype(np.float32)


_ = BAND_EDGES_HZ  # re-exported for readers of this module
