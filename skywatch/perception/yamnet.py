"""YAMNet audio features: a small pretrained AudioSet network, run with OpenCV (a core dependency).

`tools/export_yamnet.py` converts Google's published weights (Apache-2.0) to the ONNX file
shipped in `skywatch/data/models/`. This module computes the log-mel front end YAMNet was
trained with and returns, per 0.96 s patch, the 521 AudioSet scores and the 1024-d embedding.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import Any

import numpy as np

MODEL_PATH = Path(__file__).resolve().parent.parent / "data" / "models" / "yamnet_fp16.onnx"
SR = 16_000
WIN, HOP, NFFT = 400, 160, 512          # 25 ms / 10 ms
N_MEL, MEL_LO, MEL_HI = 64, 125.0, 7500.0
PATCH, PATCH_HOP = 96, 48               # 0.96 s patches, half overlapping
LOUDNESS_DBFS = -20.0
_lock = Lock()                          # cv2.dnn nets are not thread-safe


def resample(x: np.ndarray, sr: int, sr_out: int = SR) -> np.ndarray:
    """Band-limited resampling (whole-clip FFT), so content above the new Nyquist does not alias."""
    x = np.asarray(x, dtype=np.float32)
    if sr == sr_out or not len(x):
        return x
    n = max(1, int(round(len(x) * sr_out / sr)))
    spec = np.fft.rfft(x)
    out = np.zeros(n // 2 + 1, dtype=spec.dtype)
    k = min(len(spec), len(out))
    out[:k] = spec[:k]
    return (np.fft.irfft(out, n) * (n / len(x))).astype(np.float32)


@lru_cache(maxsize=1)
def _mel_matrix() -> np.ndarray:
    """HTK mel triangles in the mel domain, as tf.signal.linear_to_mel_weight_matrix builds them."""
    def mel(f: Any) -> np.ndarray:
        return 1127.0 * np.log1p(np.asarray(f) / 700.0)
    bins = mel(np.linspace(0, SR / 2, NFFT // 2 + 1))
    e = np.linspace(mel(MEL_LO), mel(MEL_HI), N_MEL + 2)
    lower = (bins[:, None] - e[:-2]) / (e[1:-1] - e[:-2])
    upper = (e[2:] - bins[:, None]) / (e[2:] - e[1:-1])
    m = np.maximum(0.0, np.minimum(lower, upper))
    m[0] = 0.0
    return m.astype(np.float32)


def log_mel_patches(x: np.ndarray, sr: int) -> np.ndarray:
    """(N, 96, 64) log-mel patches of a mono clip in [-1, 1]; a short clip is zero-padded to one patch."""
    x = resample(x, sr)
    need = WIN + (PATCH - 1) * HOP
    if len(x) < need:
        x = np.pad(x, (0, need - len(x)))
    window = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(WIN) / WIN)
    frames = np.lib.stride_tricks.sliding_window_view(x, WIN)[::HOP]
    mag = np.abs(np.fft.rfft(frames * window, NFFT)).astype(np.float32)
    lm = np.log(mag @ _mel_matrix() + 0.001)
    return np.stack([lm[i:i + PATCH] for i in range(0, len(lm) - PATCH + 1, PATCH_HOP)])


@lru_cache(maxsize=1)
def _net() -> Any:
    import cv2
    return cv2.dnn.readNetFromONNX(str(MODEL_PATH))


def infer(x: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """AudioSet scores (N, 521) and embeddings (N, 1024) for each 0.96 s patch of the clip."""
    patches = log_mel_patches(x, sr)[:, None].astype(np.float32)
    with _lock:
        net = _net()
        net.setInput(patches, "mel")
        scores, emb = net.forward(["scores", "embedding"])
    return scores, emb


def at_loudness(x: np.ndarray, dbfs: float = LOUDNESS_DBFS) -> np.ndarray:
    """The clip scaled to a fixed RMS level. YAMNet's log-mel has a fixed offset, so a quiet recording
    of a distant aircraft would otherwise be flattened towards silence."""
    x = np.asarray(x, dtype=np.float32)
    rms = float(np.sqrt(np.mean(x ** 2))) if len(x) else 0.0
    return x if rms < 1e-6 else x * np.float32(10 ** (dbfs / 20) / rms)


def embedding(x: np.ndarray, sr: int) -> np.ndarray:
    """One 1024-d vector for the clip: the patch embeddings averaged, at a fixed loudness."""
    return np.asarray(infer(at_loudness(resample(x, sr)), SR)[1].mean(axis=0), dtype=np.float64)
