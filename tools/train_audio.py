"""Train and evaluate the audio classifiers SKYWATCH ships, on openly licensed real recordings.

    git clone --depth 1 https://github.com/karolpiczak/ESC-50 data/audio/esc50
    git clone --depth 1 https://github.com/DroneDetectionThesis/Drone-detection-dataset data/audio/ddt
    git clone --depth 1 https://github.com/saarmets/fpv-drone-audio-classification-dataset data/audio/fpv
    git clone --depth 1 https://github.com/batear-io/batear-datasets data/audio/batear
    uv run --with scipy --with soundfile --with onnxruntime python tools/train_audio.py data/audio --write

Writes skywatch/data/models/audio_head.json (YAMNet embedding -> class), audio_bands.json (8 octave
bands -> class) and AUDIO_TRAINING_DATA.md (credits), and prints the evaluation in
docs/audio-classifier.md. About 10 minutes on 4 cores; features are cached with --cache.

How it is evaluated. Every prediction comes from a model that never saw that recording: ESC-50 by its
five folds (which keep all clips cut from one recording together), the other corpora by leaving the
whole corpus out. Each recording counts once, however many clips it was cut into. Degraded tests add
the air absorption of a distant source and background from the batear field recordings, which are
never trained on. Clips under NonCommercial or Sampling+ terms are tested on but never trained on,
because the resulting weights are distributed under this repository's MIT licence.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from collections import Counter
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from skywatch.models import AIRCRAFT_CLASSES, ALL_CLASSES
from skywatch.perception import yamnet
from skywatch.perception.audio_classifier import MODELS, band_energies_db
from skywatch.perception.probe import OTHER, LinearProbe

# ESC-50 has one "airplane" class; jet or propeller is read off each recording's title, and the
# recordings whose title does not say are left out.
JET = {"11687", "24796", "251959", "251957", "251962", "251963", "235956"}
PROP = {"43807", "105270", "78799", "143560", "143562", "193767", "251971",      # CC0 / CC BY
        "161099", "161100", "161103", "161105", "255371", "98866"}               # test only (NC, Sampling+)
ESC_CLASS = {"helicopter": "helicopter", "chirping_birds": "bird", "crow": "bird", "wind": "wind", "engine": "road"}
ESC_OTHER = {"insects", "chainsaw", "vacuum_cleaner", "rain", "thunderstorm", "crickets", "train", "siren", "car_horn",
             "church_bells", "sea_waves", "rooster", "dog", "footsteps", "crackling_fire", "hand_saw", "fireworks",
             "washing_machine"}
AMBIENT = {"rain", "sea_waves", "crickets", "insects", "wind", "BACKGROUND", "ambient", "ambient_kiili"}
TRAINABLE = {"CC0", "CC-BY", "CC-BY-4.0"}
HELD_OUT = "batear"            # background for the degraded tests; never trained on

CLIP_S, MAX_WINDOWS = 5.0, 12
# air absorption (ISO 9613-1, 10 C, 70 % RH) and the range over which each class is simulated, km
ABS_HZ = [0, 125, 250, 500, 1000, 2000, 4000, 8000]
ABS_DB_KM = [0.1, 0.4, 1.0, 1.9, 3.7, 9.7, 33, 117]
RANGE_KM = {"drone": (0.03, 0.35), "jet": (0.3, 6.0), "prop": (0.2, 3.0), "helicopter": (0.2, 4.0)}
N_SYNTH, N_REAL = 4, 4         # augmented copies per clip: coloured-noise and real-background
TRAIN_VIEWS = ["clean", *(f"synth{i}" for i in range(N_SYNTH)), *(f"real{i}" for i in range(N_REAL))]
TEST_VIEWS = ["clean", "snr12", "snr6"]
C = {"yamnet": 6e-4, "bands": 0.03}     # inverse L2 strength
# All classes weigh the same in training; how common aircraft are is the matcher's business (noise_prior).


@dataclass
class Rec:
    path: str
    cls: str
    corpus: str
    kind: str                  # the corpus' own label
    group: str                 # one physical recording
    fold: int
    licence: str
    title: str = ""
    author: str = ""


def manifest(root: Path) -> list[Rec]:
    out = []
    esc = root / "esc50"
    lic = {}
    for line in (esc / "LICENSE").read_text().splitlines():
        m = re.match(r"- \[(.+?)\.ogg\]:\s*clip derived from (.+) \(http.*?\) by (.*) \[(.*)\]", line.strip())
        if m:
            lic[m[1]] = (m[2], m[3], m[4])
    with open(esc / "meta" / "esc50.csv") as f:
        for r in csv.DictReader(f):
            key, kind, src = r["filename"][:-4].rsplit("-", 1)[0], r["category"], r["src_file"]
            cls = ESC_CLASS.get(kind) or (OTHER if kind in ESC_OTHER else "jet" if src in JET else "prop" if src in PROP else None)
            if cls and key in lic:       # no licence line, no use
                title, author, terms = lic[key]
                out.append(Rec(str(esc / "audio" / r["filename"]), cls, "esc50", kind, "esc" + src, int(r["fold"]), terms, title, author))
    for p in sorted((root / "ddt" / "Data" / "Audio").glob("*.wav")):
        kind = p.stem.split("_")[0]
        out.append(Rec(str(p), {"BACKGROUND": OTHER}.get(kind, kind.lower()), "ddt", kind, p.stem, 0, "CC0"))
    for p in sorted((root / "fpv").glob("*/*.wav")):
        kind = p.stem.rsplit("_", 1)[0]
        cls = "drone" if p.parent.name.startswith("fpv") else {"car": "road", "wind": "wind"}.get(kind, OTHER)
        out.append(Rec(str(p), cls, "fpv", kind, "fpv-" + kind, 0, "CC-BY-4.0"))
    for p in sorted((root / HELD_OUT / "field-tests" / "ambient" / "rural").glob("*.WAV")):
        if p.stat().st_size > 2000:      # smaller: a Git LFS pointer, not audio
            out.append(Rec(str(p), OTHER, HELD_OUT, "rural", p.stem, 0, "MIT"))
    return out


# ---------------------------------------------------------------- audio views and features
_recs: list[Rec] = []


def _init(recs: list[Rec]) -> None:
    global _recs
    _recs = recs
    import cv2
    cv2.setNumThreads(1)
    try:                                  # same graph, several times faster than OpenCV here
        import onnxruntime as ort
        o = ort.SessionOptions()
        o.intra_op_num_threads = 1
        s = ort.InferenceSession(str(yamnet.MODEL_PATH), o)
        globals()["_embed"] = lambda mel: s.run(["embedding"], {"mel": mel})[0]
    except ImportError:
        pass


def _embed(mel: np.ndarray) -> np.ndarray:
    net = yamnet._net()
    net.setInput(mel, "mel")
    return net.forward("embedding")


def read(path: str, start_s: float) -> np.ndarray:
    sr = sf.info(path).samplerate
    x, _ = sf.read(path, start=int(start_s * sr), frames=int(CLIP_S * sr), dtype="float32", always_2d=True)
    return yamnet.resample(x.mean(axis=1), sr)


def distant(x: np.ndarray, km: float, noise: np.ndarray, snr_db: float) -> np.ndarray:
    """x after km of air absorption, over a background snr_db quieter, at the classifier's loudness."""
    f = np.fft.rfftfreq(len(x), 1 / yamnet.SR)
    y = np.fft.irfft(np.fft.rfft(x) * 10 ** (-np.interp(f, ABS_HZ, ABS_DB_KM) * km / 20), len(x))
    return yamnet.at_loudness(yamnet.at_loudness(y) + yamnet.at_loudness(np.resize(noise, len(x)), yamnet.LOUDNESS_DBFS - snr_db))


def coloured_noise(rng: np.random.Generator, n: int) -> np.ndarray:
    f = np.fft.rfftfreq(n, 1 / yamnet.SR)
    return np.fft.irfft(np.fft.rfft(rng.standard_normal(n)) / np.maximum(f, 20) ** rng.uniform(0.3, 0.8), n)


def background(rng: np.random.Generator, pool: list[Rec]) -> np.ndarray:
    while True:
        r = pool[rng.integers(len(pool))]
        b = read(r.path, rng.uniform(0, max(0.0, sf.info(r.path).duration - CLIP_S)))
        if np.sqrt(np.mean(b ** 2)) > 1e-4:
            return b


def rec_features(i: int) -> list[tuple[int, np.ndarray, np.ndarray]]:
    """(record, embeddings, bands), one row per view, for each window of record i."""
    r = _recs[i]
    lo, hi = RANGE_KM.get(r.cls, (0.02, 1.0))
    # backgrounds come from the clip's own fold/corpus, so a test recording is never heard in training
    near = [q for q in _recs if (q.corpus, q.fold) == (r.corpus, r.fold) and q.kind in AMBIENT] or [q for q in _recs if q.corpus == HELD_OUT]
    held = [q for q in _recs if q.corpus == HELD_OUT]
    dur = sf.info(r.path).duration
    n = 1 if dur <= CLIP_S + 1 else min(MAX_WINDOWS, int(dur // CLIP_S))
    out = []
    for j in range(n):
        x = read(r.path, (dur - CLIP_S) * j / (n - 1) if n > 1 else 0.0)
        if np.abs(x).max() < 1e-4:
            continue
        rng = np.random.default_rng([i, j])
        views = [yamnet.at_loudness(x)]
        views += [distant(x, rng.uniform(lo, hi), coloured_noise(rng, len(x)), rng.uniform(0, 20)) for _ in range(N_SYNTH)]
        views += [distant(x, rng.uniform(lo, hi), background(rng, near), rng.uniform(0, 20)) for _ in range(N_REAL)]
        views += [distant(x, (lo + hi) / 2, background(rng, held), snr) for snr in (12, 6)]
        mel = np.stack([yamnet.log_mel_patches(v, yamnet.SR) for v in views])
        emb = _embed(mel.reshape(-1, 1, *mel.shape[2:]).astype(np.float32)).reshape(*mel.shape[:2], -1).mean(axis=1)
        bands = np.array([band_energies_db(v, yamnet.SR) for v in views])
        out.append((i, emb.astype(np.float32), (bands - bands.mean(axis=1, keepdims=True)).astype(np.float32)))
    return out


# ---------------------------------------------------------------- training
def weights(group: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Each recording counts once, then each class counts the same."""
    n = Counter(group)
    w = np.array([1 / n[g] for g in group])
    for c in set(y):
        w[y == c] /= w[y == c].sum()
    return w / w.sum()


def fit(X: np.ndarray, y: np.ndarray, group: np.ndarray, kind: str) -> LinearProbe:
    classes = sorted(set(y))
    mu, sd = X.mean(axis=0), X.std(axis=0) + 1e-4
    Xs = ((X - mu) / sd).astype(np.float32)
    Y = (y[:, None] == np.array(classes)).astype(np.float32)
    w = weights(group, y).astype(np.float32)
    d, k, lam = X.shape[1], len(classes), 1 / (C[kind] * len(y))

    def loss(t: np.ndarray) -> tuple[float, np.ndarray]:
        W, b = t[:d * k].reshape(d, k).astype(np.float32), t[d * k:].astype(np.float32)
        z = Xs @ W + b
        p = np.exp(z - z.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        err = w[:, None] * (p - Y)
        value = -(w * np.log((p * Y).sum(axis=1) + 1e-9)).sum() + 0.5 * lam * (W ** 2).sum()
        return float(value), np.concatenate([(Xs.T @ err + lam * W).ravel(), err.sum(axis=0)]).astype(np.float64)

    t = minimize(loss, np.zeros((d + 1) * k), jac=True, method="L-BFGS-B", options={"maxiter": 150}).x
    return LinearProbe(classes, kind, t[:d * k].reshape(d, k), t[d * k:], mu, sd)


@dataclass
class Data:
    X: dict[str, np.ndarray]     # feature kind -> (windows, views, features)
    y: np.ndarray
    group: np.ndarray
    corpus: np.ndarray
    fold: np.ndarray
    trainable: np.ndarray

    def train(self, kind: str, mask: np.ndarray) -> LinearProbe:
        m = mask & self.trainable
        n = len(TRAIN_VIEWS)
        X = self.X[kind][m][:, :n]
        return fit(X.reshape(-1, X.shape[-1]), np.repeat(self.y[m], n), np.repeat(self.group[m], n), kind)


def _probs(p: LinearProbe, X: np.ndarray) -> np.ndarray:
    return np.array([[d[c] for c in ALL_CLASSES] for d in (p.probs(x[None, :]) for x in X)])


def _split(a: tuple[Data, str, str, int]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    d, kind, corpus, fold = a
    te = (d.corpus == corpus) & (d.fold == fold)
    p = d.train(kind, ~te)
    return te, {v: _probs(p, d.X[kind][te][:, len(TRAIN_VIEWS) + q - 1 if q else 0]) for q, v in enumerate(TEST_VIEWS)}


def held_out_predictions(d: Data, kind: str, pool: Any) -> dict[str, np.ndarray]:
    splits = [(d, kind, c, int(f)) for c, f in sorted(set(zip(d.corpus, d.fold)))]
    out = {v: np.zeros((len(d.y), len(ALL_CLASSES))) for v in TEST_VIEWS}
    for te, q in pool.imap(_split, splits):
        for v in TEST_VIEWS:
            out[v][te] = q[v]
    return out


# ---------------------------------------------------------------- scoring
def score(P: np.ndarray, y: np.ndarray, group: np.ndarray) -> dict[str, float]:
    n = Counter(group)
    w = np.array([1 / n[g] for g in group])
    pred = np.array(ALL_CLASSES)[P.argmax(axis=1)]
    craft = np.array(AIRCRAFT_CLASSES)[P[:, :4].argmax(axis=1)]
    pa = P[:, :4].sum(axis=1)

    def mean(v: np.ndarray, m: np.ndarray) -> float:
        return float(np.average(v[m], weights=w[m]))
    r = {f"recall_{c}": mean(pred == c, y == c) for c in ALL_CLASSES}
    r["accuracy_7_classes"] = float(np.mean([r[f"recall_{c}"] for c in ALL_CLASSES]))
    r["accuracy_4_aircraft"] = float(np.mean([mean(craft == c, y == c) for c in AIRCRAFT_CLASSES]))
    r["aircraft_heard_as_aircraft"] = float(np.mean([mean(pa >= 0.5, y == c) for c in AIRCRAFT_CLASSES]))
    r["other_sounds_heard_as_aircraft"] = mean(pa >= 0.5, ~np.isin(y, AIRCRAFT_CLASSES))
    q = np.clip(P[np.arange(len(y)), [ALL_CLASSES.index(c) if c in ALL_CLASSES else 0 for c in y]], 1e-4, 1)
    r["log_loss"] = float(np.mean([mean(-np.log(q), y == c) for c in ALL_CLASSES]))      # uniform guess: ln 7 = 1.946
    return r


def interval(P: np.ndarray, y: np.ndarray, group: np.ndarray, key: str, n: int = 300) -> tuple[float, float]:
    """95 % bootstrap interval over recordings, resampled within each class."""
    rng = np.random.default_rng(0)
    rows = {(c, g): np.nonzero((y == c) & (group == g))[0] for c, g in set(zip(y, group))}
    by = {c: [k for k in sorted(rows) if k[0] == c] for c in sorted(set(y))}
    vals = []
    for _ in range(n):
        idx, grp = [], []
        for ks in by.values():
            for t, k in enumerate(rng.integers(len(ks), size=len(ks))):
                idx.append(rows[ks[k]])
                grp += [f"{ks[k][0]}{t}"] * len(rows[ks[k]])
        i = np.concatenate(idx)
        vals.append(score(P[i], y[i], np.array(grp))[key])
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def credits(recs: list[Rec]) -> str:
    esc = sorted({(r.author, r.title, r.licence, r.group[3:]) for r in recs if r.corpus == "esc50" and r.licence == "CC-BY"},
                 key=lambda t: (t[0].lower(), t[1]))
    return "\n".join([
        "# Recordings the audio classifiers were trained on", "",
        "`audio_head.json` and `audio_bands.json` were trained by `tools/train_audio.py`. No audio is redistributed here.", "",
        "* **ESC-50** (K. J. Piczak, https://github.com/karolpiczak/ESC-50): only clips whose own terms are CC0 or CC BY.",
        "  Clips under NonCommercial or Sampling+ terms were used for testing only.",
        "* **Drone Detection Dataset**, audio part (F. Svanstrom et al., https://github.com/DroneDetectionThesis/Drone-detection-dataset): CC0.",
        "* **FPV drone audio classification dataset** (Ralf Saarmets, https://github.com/saarmets/fpv-drone-audio-classification-dataset): CC BY 4.0.",
        "* **Batear Datasets** (https://github.com/batear-io/batear-datasets, MIT): test background only, not trained on.", "",
        "Excerpts were resampled, filtered and mixed with noise to train on.", "",
        "## CC BY recordings in ESC-50", "", "All from freesound.org, licensed CC BY:", "",
        *(f"* {a}: \"{t}\" (freesound {s})" for a, t, _, s in esc), ""])


def rounded(p: LinearProbe) -> LinearProbe:
    """Five significant digits: a quarter of the file size, same predictions."""
    def r(a: np.ndarray) -> np.ndarray:
        return np.array([float(f"{v:.5g}") for v in a.ravel()]).reshape(a.shape)
    return LinearProbe(p.classes, p.kind, r(p.W), r(p.b), r(p.mu), r(p.sd))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("root", type=Path, help="folder holding esc50/, ddt/, fpv/ and batear/")
    ap.add_argument("--cache", type=Path, help="keep the features in this .npz and reuse them")
    ap.add_argument("--write", action="store_true", help="retrain on everything and write the shipped files")
    ap.add_argument("--out-json", type=Path)
    a = ap.parse_args()
    recs = manifest(a.root)
    print(json.dumps({c: len({r.group for r in recs if r.cls == c}) for c in [*ALL_CLASSES, OTHER]}), "recordings", flush=True)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    with Pool(os.cpu_count(), _init, (recs,)) as pool:
        if a.cache and a.cache.exists():
            z = np.load(a.cache)
            idx, emb, bands = z["idx"], z["emb"], z["bands"]
        else:
            rows = [r for rs in pool.imap(rec_features, range(len(recs)), chunksize=4) for r in rs]
            idx, emb, bands = np.array([r[0] for r in rows]), np.stack([r[1] for r in rows]), np.stack([r[2] for r in rows])
            if a.cache:
                np.savez(a.cache, idx=idx, emb=emb, bands=bands)
        rs = [recs[i] for i in idx]
        d = Data({"yamnet": emb, "bands": bands}, *(np.array([getattr(r, k) for r in rs]) for k in ("cls", "group", "corpus", "fold")),
                 np.array([r.licence in TRAINABLE for r in rs]))
        result: dict[str, Any] = {}
        for kind in ("yamnet", "bands"):
            pred = held_out_predictions(d, kind, pool)
            for v in TEST_VIEWS:
                s: dict[str, Any] = {k: round(x, 3) for k, x in score(pred[v], d.y, d.group).items()}
                for key in ("accuracy_7_classes", "accuracy_4_aircraft"):
                    s[key + "_95ci"] = [round(x, 3) for x in interval(pred[v], d.y, d.group, key)]
                result[f"{kind}/{v}"] = s
                print(kind, v, json.dumps(s), flush=True)
    if a.out_json:
        a.out_json.write_text(json.dumps(result, indent=1) + "\n")
    if a.write:
        for kind, name in (("yamnet", "audio_head.json"), ("bands", "audio_bands.json")):
            rounded(d.train(kind, np.ones(len(d.y), dtype=bool))).save(MODELS / name)
        (MODELS / "AUDIO_TRAINING_DATA.md").write_text(credits([r for r in recs if r.licence in TRAINABLE]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
