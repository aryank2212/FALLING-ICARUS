"""Evidence assessment: a small calibrated model of *what kind of source* made an incident.

The brain writes the report, but it should not be the only thing that decides how sure the report
sounds. This module turns the fusion evidence into probabilities for three kinds of source

* ``uncooperative``: a real aircraft or drone that broadcasts no ADS-B
* ``known_adsb``:    an ADS-B aircraft the matcher failed to attribute
* ``noise``:         not an aircraft at all (wind, road, birds)

and is used in three places: the brain gets it as evidence, :class:`ScriptedBrain` reports it, and
:func:`check_verdict` compares it with whatever verdict the brain submits. A model that was talked
into "it is only noise" by text in its data then ends up with a low confidence and a visible warning.

The model is a softmax regression on five numbers, fit on the tuning seeds in ``eval/fit_assessment.py``
(never on the benchmark seeds). Acoustic class identity is deliberately not a feature: the simulator
only hides drones and helicopters, so a model that saw the class would learn "a jet is never
uncooperative", which is a fact about the simulator and not about the sky.

Limits: the training data is synthetic. SNR in particular depends on the microphone, so refit on
labelled recordings before trusting the numbers on real nodes.
"""

from __future__ import annotations

import math
import re
from typing import Any

from ..models import AIRCRAFT_CLASSES

KINDS = ("uncooperative", "known_adsb", "noise")
FEATURES = ("p_aircraft_logit", "top_class_logit", "max_snr_10db", "corroborated", "best_posterior")

# Written by `python -m skywatch.eval.fit_assessment`. One row per kind: a weight per feature, then the bias.
WEIGHTS: dict[str, tuple[float, ...]] = {
    "uncooperative": (1.028, 0.394, 1.645, 0.850, -1.759, -3.477),
    "known_adsb": (1.143, -0.412, -1.605, -0.822, 4.558, -0.354),
    "noise": (-2.172, 0.017, -0.041, -0.028, -2.799, 3.831),
}


def _logit(p: float) -> float:
    p = min(max(p, 0.02), 0.98)
    return math.log(p / (1 - p))


def features(events: list[dict[str, Any]], results: list[dict[str, Any]], corroborated: bool) -> list[float]:
    pa = [float(r["p_aircraft"]) for r in results] or [0.5]
    top = [max((float(e["class_probs"].get(c, 0.0)) for c in AIRCRAFT_CLASSES), default=0.0) for e in events] or [0.25]
    snr = max((float(e["snr_db"]) for e in events), default=10.0)
    post = max((float(r["candidates"][0]["posterior"]) for r in results if r["candidates"]), default=0.0)
    return [_logit(sum(pa) / len(pa)), _logit(max(top)), min(max(snr, 0.0), 40.0) / 10, float(corroborated), post]


def pooled_class(events: list[dict[str, Any]]) -> str | None:
    """Aircraft class with the highest joint likelihood over all events of the incident."""
    if not events:
        return None
    return max(AIRCRAFT_CLASSES, key=lambda c: sum(math.log(0.02 + float(e["class_probs"].get(c, 0.0))) for e in events))


def predict(x: list[float]) -> dict[str, float]:
    z = {k: sum(w * v for w, v in zip(ws, [*x, 1.0])) for k, ws in WEIGHTS.items()}
    m = max(z.values())
    e = {k: math.exp(v - m) for k, v in z.items()}
    s = sum(e.values())
    # five numbers never justify certainty: keep 1% for each alternative
    return {k: round(0.97 * v / s + 0.01, 3) for k, v in e.items()}


def assess(events: list[dict[str, Any]], results: list[dict[str, Any]], corroborated: bool) -> dict[str, Any]:
    """``events`` and ``results`` are ``to_dict()`` forms, so a recorded case can be assessed again later."""
    p = predict(features(events, results, corroborated))
    return {"probabilities": p, "leading": max(p, key=lambda k: p[k]), "aircraft_class": pooled_class(events),
            "note": "calibrated on synthetic scenarios from p_aircraft, class certainty, SNR, corroboration and the best ADS-B posterior"}


# ------------------------------------------------------------------ verdicts
_KIND_PATTERNS = (
    ("unresolved", r"\bun(resolved|determined)\b|\binconclusive\b"),
    ("uncooperative", r"\b(non-?|un)co-?operative\b|\b(no|without|lacking)\s+(an?\s+)?(ads-?b|transponder)|\btransponder[- ]off\b"),
    ("noise", r"\bnoise\b|\bbirds?\b|\bwind\b|\broad\b|\btraffic\s+noise\b|\bnon-?aircraft\b"),
    ("sensor_fault", r"\b(sensor|node|microphone|clock)\s+(fault|failure|error|malfunction)|\b(spoofed|faulty)\s+(sensor|node)\b"),
    ("spoofed_adsb", r"\bspoof\w*\s+(ads-?b|track|position|gnss|gps)|\b(ads-?b|gnss|gps)\s+(spoof|jam)\w*"),
    ("known_adsb", r"\bknown\b|\bads-?b\b|\bmis-?\s?(timed|classified|attributed|matched)\b"),
    ("uncooperative", r"\bunidentified\b|\bunknown\b|\bdrones?\b|\buas\b|\buav\b|\bhelicopter\b|\bquadcopter\b"),
)
# Nothing these sensors measure can show that a source is safe or authorised, so no verdict may say it.
_ASSURANCE = re.compile(r"\b(no\s+threat|not\s+a\s+threat|friendly|authori[sz]ed|harmless|benign|safe|cleared|false\s+alarm|"
                        r"nothing\s+found|no\s+anomaly|all\s+clear)\b", re.IGNORECASE)
VERDICT_HELP = ("the classification must say what kind of source it was: non-cooperative <drone|helicopter|prop|jet>, a known ADS-B "
                "aircraft, non-aircraft noise, a sensor fault, spoofed ADS-B, or 'unresolved'. It may not call a source safe, "
                "friendly or authorised: no sensor here measures that")
UNASSESSED_CAP = 0.5   # sensor fault and ADS-B spoofing are outside the model: possible, never confident
HEADROOM = 0.3         # how far weather, map or registry evidence may lift a brain above the assessment


def claims_safety(text: str) -> bool:
    return _ASSURANCE.search(text) is not None


def verdict_kind(label: str) -> str | None:
    if claims_safety(label):
        return None
    c = " ".join(label.casefold().split())
    return next((k for k, pat in _KIND_PATTERNS if re.search(pat, c)), None)


def verdict_class(label: str) -> str | None:
    c = label.casefold()
    alias = {"quadcopter": "drone", "uas": "drone", "uav": "drone", "propeller": "prop"}
    return next((k for k in AIRCRAFT_CLASSES if re.search(rf"\b{k}s?\b", c)), None) or \
        next((v for k, v in alias.items() if re.search(rf"\b{k}s?\b", c)), None)


def check_verdict(classification: str, confidence: float, assessment: dict[str, Any]) -> dict[str, Any]:
    """Compare a brain's verdict with the assessment. Returns the confidence the evidence can carry."""
    kind = verdict_kind(classification)
    p = assessment["probabilities"]
    out: dict[str, Any] = {"kind": kind, "submitted_confidence": round(confidence, 3), "assessment": p,
                           "leading": assessment["leading"], "disputed": False}
    if kind is None or kind == "unresolved":
        cap = 0.0
    elif kind in p:
        cap = min(1.0, p[kind] + HEADROOM)
        out["disputed"] = p[assessment["leading"]] - p[kind] >= 0.5
    else:
        cap = UNASSESSED_CAP
    out["confidence"] = round(min(confidence, cap), 3)
    return out
