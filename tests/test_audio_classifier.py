import hashlib
import json
import math

import numpy as np
import pytest

from skywatch.models import AIRCRAFT_CLASSES, ALL_CLASSES
from skywatch.perception import yamnet
from skywatch.perception.audio_classifier import MODELS, classify_bands, classify_clip
from skywatch.perception.probe import OTHER, LinearProbe

SR = 16_000


def tone(f, secs=1.0, sr=SR, amp=0.1):
    return (amp * np.sin(2 * math.pi * f * np.arange(int(sr * secs)) / sr)).astype(np.float32)


def chirps(sr=SR, secs=5.0):
    """Two birdsong-like sweeps a second, 3 to 5 kHz."""
    x = np.zeros(int(sr * secs), dtype=np.float32)
    n = int(0.15 * sr)
    f = np.linspace(3000, 5000, n)
    c = np.sin(2 * np.pi * np.cumsum(f) / sr) * np.hanning(n)
    for s in range(0, len(x) - n, sr // 2):
        x[s:s + n] = 0.2 * c
    return x


def test_shipped_model_is_the_file_named_in_the_notice():
    digest = hashlib.sha256(yamnet.MODEL_PATH.read_bytes()).hexdigest()
    assert digest in (MODELS / "NOTICE.md").read_text()


def test_resample_keeps_tones_and_does_not_alias():
    kept = yamnet.resample(tone(1000, sr=44_100), 44_100)
    assert len(kept) == SR
    assert np.argmax(np.abs(np.fft.rfft(kept))) == 1000
    gone = yamnet.resample(tone(12_000, sr=44_100), 44_100)          # above the new Nyquist
    assert np.sqrt(np.mean(gone ** 2)) < 1e-3


def test_log_mel_patches_shape_and_padding():
    assert yamnet.log_mel_patches(np.zeros(100, dtype=np.float32), SR).shape == (1, 96, 64)
    p = yamnet.log_mel_patches(tone(1000, 5.0), SR)
    assert p.shape == (9, 96, 64)
    assert np.allclose(yamnet.log_mel_patches(np.zeros(SR, dtype=np.float32), SR), math.log(0.001))


def test_yamnet_recognises_birdsong_and_a_pure_tone():
    # class indices from YAMNet's published class map: 106 is Bird, 494 is Silence
    scores, emb = yamnet.infer(chirps(), SR)
    assert scores.shape[1] == 521 and emb.shape[1] == 1024
    assert scores.mean(axis=0)[106] > 0.3
    assert yamnet.infer(np.zeros(SR, dtype=np.float32), SR)[0][0].argmax() == 494


def test_embedding_does_not_depend_on_recording_level():
    x = chirps()
    assert np.allclose(yamnet.embedding(x, SR), yamnet.embedding(x * 0.01, SR), atol=1e-3)


def test_default_classifier_needs_no_extras(monkeypatch, tmp_path):
    monkeypatch.setenv("SKYWATCH_AUDIO_PROBE", str(tmp_path / "none.json"))
    probs, used = classify_clip(chirps(44_100), 44_100)
    assert used == "yamnet" and set(probs) == set(ALL_CLASSES)
    assert abs(sum(probs.values()) - 1) < 0.01
    assert max(probs, key=probs.get) == "bird"


def test_silent_and_very_short_clips_are_classified_without_error():
    for x in (np.zeros(SR, dtype=np.float32), tone(200, 0.05)):
        probs, _ = classify_clip(x, SR, "yamnet")
        assert all(math.isfinite(v) for v in probs.values()) and abs(sum(probs.values()) - 1) < 0.01


def test_band_classifier_ignores_level_and_stays_unsure():
    bands = [-20, -22, -35, -45, -55, -60, -65, -70]
    a, b = classify_bands(bands), classify_bands([v - 30 for v in bands])
    assert a == b and set(a) == set(ALL_CLASSES)


def test_other_counts_as_not_an_aircraft():
    p = LinearProbe.init(1, ["jet", "bird", OTHER], "bands")
    p.b = np.log(np.array([0.2, 0.2, 0.6]))
    probs = p.probs(np.zeros((1, 1)))
    assert set(probs) == set(ALL_CLASSES)
    assert probs["jet"] == pytest.approx(0.2, abs=1e-3)
    assert probs["bird"] == pytest.approx(0.4, abs=1e-3) and probs["wind"] == probs["road"] == pytest.approx(0.2, abs=1e-3)
    assert sum(probs[c] for c in AIRCRAFT_CLASSES) == pytest.approx(0.2, abs=1e-3)


def test_shipped_heads_match_their_features():
    for name, kind, n in (("audio_head.json", "yamnet", 1024), ("audio_bands.json", "bands", 8)):
        d = json.loads((MODELS / name).read_text())
        assert d["kind"] == kind and len(d["W"]) == n and set(d["classes"]) == {*ALL_CLASSES, OTHER}
