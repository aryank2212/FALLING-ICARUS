"""`skywatch train-probe` (#16) and `skywatch audio-eval` (#22): train and evaluate audio classifiers
on a folder of labelled clips (<dir>/<class>/*.wav)."""

from __future__ import annotations

import argparse
import json

import numpy as np


def _feats(clips, kind):
    from ..perception.probe import features
    return np.array([features(x, sr, kind) for x, sr, _, _ in clips]), [c for _, _, c, _ in clips]


def cmd_train(a: argparse.Namespace) -> int:
    from ..perception.probe import LinearProbe, load_clips, report, split
    clips = load_clips(a.clips)
    if len({c for _, _, c, _ in clips}) < 2:
        print("need clips for at least two classes")
        return 2
    X, y = _feats(clips, a.features)
    tr, te = split(list(range(len(y))), y, a.test_frac)
    classes = sorted(set(y))
    probe = LinearProbe.init(X.shape[1], classes, a.features).fit(X[tr], [y[i] for i in tr], epochs=a.epochs)
    rep = report([y[i] for i in te], probe.predict(X[te])) if te else {"accuracy": None}
    probe.save(a.out)
    print(json.dumps({"train": len(tr), "test": len(te), "features": a.features, "saved": a.out, "test_report": rep}, indent=1))
    return 0


def cmd_eval(a: argparse.Namespace) -> int:
    import os

    from ..perception.audio_classifier import classify_clip
    from ..perception.probe import load_clips, report
    if a.probe:
        os.environ["SKYWATCH_AUDIO_PROBE"] = a.probe
    clips = load_clips(a.clips)
    y, pred, used = [], [], set()
    for x, sr, c, _ in clips:
        probs, b = classify_clip(x, sr, a.backend)
        used.add(b)
        y.append(c)
        pred.append(max(probs.items(), key=lambda kv: kv[1])[0])
    print(json.dumps({"backend": sorted(used), **report(y, pred)}, indent=1))
    return 0


def register(sub) -> None:
    p = sub.add_parser("train-probe", help="train a linear-probe audio classifier on <dir>/<class>/*.wav")
    p.add_argument("--clips", required=True)
    p.add_argument("--features", choices=["yamnet", "bands", "spectral", "panns_embedding", "panns_labels"], default="yamnet",
                   help="panns_labels = learn the AudioSet->class map (class-map tuning); needs .[audio]")
    p.add_argument("--out", default="data/models/audio_probe.json")
    p.add_argument("--test-frac", type=float, default=0.3)
    p.add_argument("--epochs", type=int, default=400)
    p.set_defaults(fn=cmd_train)
    p = sub.add_parser("audio-eval", help="per-class precision/recall of an audio backend on labelled clips")
    p.add_argument("--clips", required=True)
    p.add_argument("--backend", choices=["yamnet", "bands", "panns", "probe", "auto"], default="auto")
    p.add_argument("--probe", help="probe JSON for --backend probe")
    p.set_defaults(fn=cmd_eval)
