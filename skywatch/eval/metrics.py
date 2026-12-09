"""Metrics over labelled events.

Truth label formats (sim, or hand-labelled real recordings):
  adsb:<icao24>[:<class>]     heard aircraft that broadcast ADS-B
  unknown:<class>[:<id>]      aircraft-like source with no ADS-B (drone, transponder off)
  noise:<kind>                bird / wind / road / other non-aircraft sound
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any

from ..fusion.matcher import MatchResult
from ..models import AIRCRAFT_CLASSES, AcousticEvent


def parse_truth(t: str) -> tuple[str, str | None, str | None]:
    """-> (kind, icao24 or object id, class)"""
    parts = t.split(":")
    kind = parts[0]
    if kind == "adsb":
        return kind, parts[1], parts[2] if len(parts) > 2 else None
    if kind == "unknown":
        return kind, parts[2] if len(parts) > 2 else None, parts[1]
    return kind, None, parts[1] if len(parts) > 1 else None


def prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4), "tp": tp, "fp": fp, "fn": fn}


@dataclass
class EvalResult:
    n_events: int
    counts: dict[str, int]
    track_matching: dict[str, float]
    unknown_flag: dict[str, float]
    false_alarm_rate_noise: float
    adsb_flagged_unknown_rate: float
    class_acoustic: dict[str, dict[str, float]]
    class_fused: dict[str, dict[str, float]]
    objects_detected: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _class_prf(pairs: list[tuple[str, str]]) -> dict[str, dict[str, float]]:
    out = {}
    for c in AIRCRAFT_CLASSES:
        tp = sum(1 for t, p in pairs if t == c and p == c)
        fp = sum(1 for t, p in pairs if t != c and p == c)
        fn = sum(1 for t, p in pairs if t == c and p != c)
        out[c] = prf(tp, fp, fn)
    acc = sum(t == p for t, p in pairs) / len(pairs) if pairs else 0.0
    out["_accuracy"] = {"value": round(acc, 4), "n": len(pairs)}
    return out


def evaluate(events: list[AcousticEvent], results: list[MatchResult]) -> EvalResult:
    ev = {e.event_id: e for e in events}
    counts: Counter[str] = Counter()
    m_tp = m_fp = m_fn = 0
    u_tp = u_fp = u_fn = 0
    noise_n = noise_flag = adsb_n = adsb_unk = 0
    pairs_ac: list[tuple[str, str]] = []
    pairs_fu: list[tuple[str, str]] = []
    hidden_heard: set[str] = set()
    hidden_flagged: set[str] = set()
    for r in results:
        e = ev[r.event_id]
        if not e.truth:
            continue
        kind, ident, cls = parse_truth(e.truth)
        counts[f"{kind}->{r.status}"] += 1
        # track matching
        if r.status == "matched":
            if kind == "adsb" and r.icao24 == ident:
                m_tp += 1
            else:
                m_fp += 1
                if kind == "adsb":
                    m_fn += 1
        elif kind == "adsb":
            m_fn += 1
        # unknown flag
        flagged = r.status == "unknown"
        if kind == "unknown":
            hidden_heard.add(ident or e.event_id)
            if flagged:
                u_tp += 1
                hidden_flagged.add(ident or e.event_id)
            else:
                u_fn += 1
        elif flagged:
            u_fp += 1
        if kind == "noise":
            noise_n += 1
            noise_flag += flagged
        if kind == "adsb":
            adsb_n += 1
            adsb_unk += flagged
        if kind in ("adsb", "unknown") and cls:
            pairs_ac.append((cls, r.acoustic_class))
            pairs_fu.append((cls, r.fused_class))
    return EvalResult(
        n_events=len(results), counts=dict(sorted(counts.items())),
        track_matching=prf(m_tp, m_fp, m_fn), unknown_flag=prf(u_tp, u_fp, u_fn),
        false_alarm_rate_noise=round(noise_flag / noise_n, 4) if noise_n else 0.0,
        adsb_flagged_unknown_rate=round(adsb_unk / adsb_n, 4) if adsb_n else 0.0,
        class_acoustic=_class_prf(pairs_ac), class_fused=_class_prf(pairs_fu),
        objects_detected={"hidden_objects_heard": len(hidden_heard), "hidden_objects_flagged": len(hidden_flagged)})


def merge(evals: list[EvalResult]) -> dict[str, Any]:
    """Pool counts across runs (micro-average)."""
    def pool(key: str) -> dict[str, float]:
        tp = sum(getattr(e, key)["tp"] for e in evals)
        fp = sum(getattr(e, key)["fp"] for e in evals)
        fn = sum(getattr(e, key)["fn"] for e in evals)
        return prf(tp, fp, fn)

    def pool_cls(key: str) -> dict[str, Any]:
        out = {}
        for c in AIRCRAFT_CLASSES:
            tp = sum(getattr(e, key)[c]["tp"] for e in evals)
            fp = sum(getattr(e, key)[c]["fp"] for e in evals)
            fn = sum(getattr(e, key)[c]["fn"] for e in evals)
            out[c] = prf(tp, fp, fn)
        n = sum(getattr(e, key)["_accuracy"]["n"] for e in evals)
        acc = sum(getattr(e, key)["_accuracy"]["value"] * getattr(e, key)["_accuracy"]["n"] for e in evals)
        out["_accuracy"] = {"value": round(acc / n, 4) if n else 0.0, "n": n}
        return out

    counts: Counter[str] = Counter()
    for e in evals:
        counts.update(e.counts)
    noise = sum(v for k, v in counts.items() if k.startswith("noise->"))
    adsb = sum(v for k, v in counts.items() if k.startswith("adsb->"))
    heard = sum(e.objects_detected["hidden_objects_heard"] for e in evals)
    flagged = sum(e.objects_detected["hidden_objects_flagged"] for e in evals)
    return {
        "runs": len(evals), "n_events": sum(e.n_events for e in evals), "counts": dict(sorted(counts.items())),
        "track_matching": pool("track_matching"), "unknown_flag": pool("unknown_flag"),
        "false_alarm_rate_noise": round(counts.get("noise->unknown", 0) / noise, 4) if noise else 0.0,
        "adsb_flagged_unknown_rate": round(counts.get("adsb->unknown", 0) / adsb, 4) if adsb else 0.0,
        "class_acoustic": pool_cls("class_acoustic"), "class_fused": pool_cls("class_fused"),
        "hidden_objects": {"heard": heard, "flagged": flagged, "recall": round(flagged / heard, 4) if heard else 0.0},
    }
