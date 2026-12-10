"""`skywatch calibration`: reliability diagram and temperature fit for the fusion posteriors."""

from __future__ import annotations

import argparse
import json
from typing import Any


def run(a: argparse.Namespace) -> int:
    from ..cli import _params
    from ..eval.calibration import ascii_diagram, fit_temperature, summary
    from ..fusion.matcher import FusionParams
    from ..ingest.replay import load_session
    from ..pipeline import redecide, run_fusion
    from ..sim.synthetic import generate
    p = _params(a.params)
    worlds: list[Any] = [load_session(a.session)] if a.session else [generate(seed=int(s)) for s in a.seeds.split(",")]
    if not any(e.truth for w in worlds for e in w.events):
        print("no labelled events (truth field) to calibrate against")
        return 2
    outs = [run_fusion(w.stations, w.tracks, w.events, p, weather=(getattr(w, "context", None) or {}).get("weather"))
            for w in worlds]
    t, curve = fit_temperature([o.scored for o in outs], outs[0].params) if a.fit else (p.temperature, [])
    sets = []
    for w, o in zip(worlds, outs):
        q = FusionParams.from_dict({**o.params.to_dict(), "temperature": t})
        sets.append((w.events, redecide(o.scored, q)))
    sm = summary(sets)
    if a.json:
        print(json.dumps({"temperature": t, "curve": curve, **sm}, indent=2))
        return 0
    if a.fit:
        print(f"fitted temperature T = {t} (NLL {dict(curve)[t]:.3f}; at T=1: {dict(curve).get(1.0, float('nan')):.3f})")
    for k, label in (("match", "best candidate is the true aircraft"), ("unknown", "p(unknown) vs. truly no ADS-B")):
        print(f"\n{label}: n={sm[k]['n']} ECE={sm[k]['ece']} Brier={sm[k]['brier']}")
        print(ascii_diagram(sm[k]["bins"]))
    return 0


def register(sub) -> None:
    p = sub.add_parser("calibration", help="reliability diagram (ECE) and temperature fit of fusion posteriors")
    p.add_argument("--session", help="hand-labelled recorded session (else synthetic seeds)")
    p.add_argument("--seeds", default="1,2,3,4,5", help="synthetic seeds when no session is given")
    p.add_argument("--params", help="eval_results.json with best_params")
    p.add_argument("--fit", action="store_true", help="fit the temperature on these data")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=run)
