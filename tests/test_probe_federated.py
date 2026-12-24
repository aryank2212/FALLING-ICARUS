import json
import wave

import numpy as np

from skywatch.cli import main
from skywatch.models import ALL_CLASSES
from skywatch.perception.audio_classifier import classify_clip
from skywatch.perception.federated import simulate, trimmed_mean
from skywatch.perception.probe import LinearProbe, synthetic_clip


def _write_clips(root, per=6):
    rng = np.random.default_rng(1)
    for c in ("drone", "bird", "wind", "jet"):
        (root / c).mkdir(parents=True)
        for k in range(per):
            x = (synthetic_clip(c, rng) * 32767).astype("<i2")
            with wave.open(str(root / c / f"{k}.wav"), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(16000)
                w.writeframes(x.tobytes())
    (root / "people").mkdir()          # not a SKYWATCH class: must be skipped


def test_train_eval_and_classifier_uses_probe(tmp_path, capsys, monkeypatch):
    _write_clips(tmp_path / "clips")
    out = tmp_path / "probe.json"
    assert main(["train-probe", "--features", "spectral", "--clips", str(tmp_path / "clips"), "--out", str(out)]) == 0
    txt = capsys.readouterr().out
    assert "skipping folder 'people'" in txt
    rep = json.loads(txt[txt.index("{"):])
    assert rep["test_report"]["accuracy"] >= 0.8
    p = LinearProbe.load(out)
    assert set(p.classes) == {"drone", "bird", "wind", "jet"} and p.kind == "spectral"
    monkeypatch.setenv("SKYWATCH_AUDIO_PROBE", str(out))
    probs, used = classify_clip(synthetic_clip("drone", np.random.default_rng(5)), 16000)
    assert used == "probe:spectral" and max(probs, key=probs.get) == "drone" and set(probs) == set(ALL_CLASSES)
    assert classify_clip(synthetic_clip("drone", np.random.default_rng(5)), 16000, "bands")[1] == "bands"
    assert main(["audio-eval", "--clips", str(tmp_path / "clips"), "--backend", "probe", "--probe", str(out)]) == 0
    txt = capsys.readouterr().out
    ev = json.loads(txt[txt.index("{"):])
    assert ev["backend"] == ["probe:spectral"] and ev["accuracy"] >= 0.8


def test_trimmed_mean_resists_outliers():
    stack = np.array([[1.0, 2.0], [1.1, 2.1], [0.9, 1.9], [100.0, -100.0], [1.0, 2.0]])
    assert np.allclose(trimmed_mean(stack, 1), [1.0333, 1.9667], atol=1e-3)
    assert abs(stack.mean(axis=0)[0] - 20.8) < 1e-9


def test_federated_simulation_poisoning():
    r = simulate(n_clients=5, per_class=6, attackers=1, attack="scale", rounds=6)
    assert r["trimmed"] >= 0.9 and r["fedavg"] < r["trimmed"]
