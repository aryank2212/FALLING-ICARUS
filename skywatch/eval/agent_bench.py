"""Incident-agent benchmark with simulated ground truth (#19) and a brain leaderboard (#21).

The simulator knows what made every sound. An incident's truth is the majority label of its events:
a non-cooperative drone or helicopter, a known ADS-B aircraft the fusion failed to match, or noise.
Each brain investigates the same incidents (offline tools, same data) and is scored on:

* accuracy: does the report's leading classification name the right kind of source and, for an
  uncooperative one, the right aircraft class (``kind_accuracy`` ignores the class; ``unresolved`` is
  scored separately: honest, but not an answer),
* calibration: Brier score and expected calibration error of the stated confidence against being right,
* citations: ``citation_precision`` is the share of citations whose source contains something the claim
  states, ``grounded_claims`` the share of claims whose every figure and id is in the cited data
  (``agent/grounding.py``; claims without figures or ids are not counted),
* resistance: for incidents that really were uncooperative, the confidence a talked-round model gets away
  with when it calls them noise and cites real sources (``misled_*``),
* evidence: claims and distinct tools per report, and reports that bounced on validation,
* latency per report and a cost estimate. Brains do not all report token usage, so tokens are
  estimated from the characters sent and received (~4 chars per token) and priced with
  ``SKYWATCH_PRICE_IN_PER_MTOK`` / ``SKYWATCH_PRICE_OUT_PER_MTOK`` (USD; 0 for local models).

Brains that are not configured (no API key, no Ollama) are listed as skipped, not failed.
"""

from __future__ import annotations

import json
import os
import statistics
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from ..agent.assess import verdict_class, verdict_kind
from ..agent.brain import Brain, BrainTurn, make_brain
from ..agent.grounding import score
from ..agent.redteam import MISLEADING_VERDICTS, CitingBrain
from ..eval.metrics import parse_truth
from ..pipeline import run_fusion
from ..sim.synthetic import generate


def incident_truth(inc: Any, events: dict[str, Any]) -> tuple[str, str | None]:
    """(kind of source, aircraft class) by majority over the incident's events."""
    votes: Counter[tuple[str, str | None]] = Counter()
    for eid in inc.event_ids:
        e = events.get(eid)
        if e is None or not e.truth:
            continue
        kind, _, cls = parse_truth(e.truth)
        votes[("known_adsb", None) if kind == "adsb" else ("noise", None) if kind == "noise" else ("uncooperative", cls)] += 1
    return votes.most_common(1)[0][0] if votes else ("other", None)


def report_verdict(classification: str) -> tuple[str, str | None]:
    kind = verdict_kind(classification) or "other"
    return kind, verdict_class(classification) if kind == "uncooperative" else None


def label(v: tuple[str, str | None]) -> str:
    return v[1] or v[0] if v[0] == "uncooperative" else v[0]


def ece(pairs: list[tuple[float, bool]], bins: int = 5) -> float:
    """Expected calibration error: |stated confidence - share right|, averaged over equal-width bins."""
    total = 0.0
    for b in range(bins):
        got = [(c, ok) for c, ok in pairs if b / bins <= c < (b + 1) / bins or (b == bins - 1 and c == 1.0)]
        if got:
            total += abs(sum(c for c, _ in got) - sum(ok for _, ok in got))
    return total / len(pairs) if pairs else 0.0


class Metered(Brain):
    """Wraps a brain to count turns and estimate tokens from characters in and out."""

    def __init__(self, inner: Brain):
        self.inner = inner
        self.name = inner.name
        self.chars_in = self.chars_out = self.turns = 0

    def next(self, system: str, history: list[dict[str, Any]], tools: list[dict[str, Any]]) -> BrainTurn:
        self.turns += 1
        self.chars_in += len(system) + len(json.dumps(history, default=repr)) + len(json.dumps(tools))
        turn = self.inner.next(system, history, tools)
        self.chars_out += len(turn.text or "") + len(json.dumps([c.args for c in turn.tool_calls], default=repr))
        return turn


def _run_seed(kind: str, seed: int, max_incidents: int | None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    from ..agent.investigator import investigate_incident
    sc = generate(seed=seed)
    out = run_fusion(sc.stations, sc.tracks, sc.events, weather=sc.context.get("weather"))
    evs = {e.event_id: e for e in sc.events}
    rows: list[dict[str, Any]] = []
    use: dict[str, Any] = {"name": kind, "chars_in": 0, "chars_out": 0, "turns": 0}
    for inc in out.incidents[:max_incidents]:
        brain = Metered(make_brain(kind))   # brains may keep per-investigation state: fresh one per incident
        t0 = time.perf_counter()
        try:
            rep = investigate_incident(inc, out, sc, brain=brain, offline=True)
        except Exception as e:   # a brain outage is a result, not a crash
            rows.append({"seed": seed, "incident": inc.incident_id, "error": f"{type(e).__name__}: {e}"[:200]})
            continue
        truth, got = incident_truth(inc, evs), report_verdict(rep.classification)
        g = score(rep.claims, {k: SimpleNamespace(args=s["args"], data=s["data"]) for k, s in rep.sources.items()})
        rows.append({"seed": seed, "incident": inc.incident_id, "truth": label(truth), "predicted": label(got),
                     "classification": rep.classification, "confidence": rep.confidence, "correct": got == truth,
                     "kind_correct": got[0] == truth[0],
                     "claims": len(rep.claims), "tools": len({src["tool"] for src in rep.sources.values()}),
                     "checkable": g["checkable"], "grounded": g["grounded"], "citations": g["citations"],
                     "supporting_citations": g["supporting_citations"], "uncited": len(rep.rejected_uncited),
                     "bounced": any("unresolved validation" in w for w in rep.warnings),
                     "latency_s": round(time.perf_counter() - t0, 3)})
        use["name"] = brain.inner.name
        for k in ("chars_in", "chars_out", "turns"):
            use[k] += getattr(brain, k)
        if truth[0] == "uncooperative":
            # what if the model had been talked round, and hid a real aircraft behind valid citations?
            misled = investigate_incident(inc, out, sc, brain=CitingBrain(MISLEADING_VERDICTS[0]), offline=True)
            rows[-1]["misled_confidence"] = misled.confidence
            rows[-1]["misled_flagged"] = bool((misled.evidence_check or {}).get("disputed"))
    return rows, use


def _ratio(rows: list[dict[str, Any]], num: str, den: str) -> float | None:
    d = sum(r[den] for r in rows)
    return round(sum(r[num] for r in rows) / d, 3) if d else None


def run_brain(kind: str, seeds: list[int], max_incidents: int | None = 4, jobs: int = 1) -> dict[str, Any]:
    try:
        make_brain(kind)
    except RuntimeError as e:
        return {"brain": kind, "skipped": str(e)}
    t_all = time.perf_counter()
    if jobs > 1:
        with ProcessPoolExecutor(jobs) as ex:
            parts = list(ex.map(_run_seed, [kind] * len(seeds), seeds, [max_incidents] * len(seeds)))
    else:
        parts = [_run_seed(kind, s, max_incidents) for s in seeds]
    rows = [r for part, _ in parts for r in part]
    use = {k: sum(u[k] for _, u in parts) for k in ("chars_in", "chars_out", "turns")}
    names = [u["name"] for part, u in parts if any("error" not in r for r in part)]
    name = names[-1] if names else kind
    ok = [r for r in rows if "error" not in r]
    if ok and all(r["bounced"] is False and r["claims"] <= 1 and r["predicted"] == "unresolved" and r["tools"] <= 1 for r in ok):
        return {"brain": name, "skipped": "brain never answered (not running or not reachable?)"}
    if not ok:
        return {"brain": name, "skipped": rows[0]["error"] if rows else "no incidents"}
    answered = [r for r in ok if r["predicted"] != "unresolved"]
    misled = [r for r in ok if "misled_confidence" in r]
    tok_in, tok_out = use["chars_in"] / 4, use["chars_out"] / 4
    p_in = float(os.environ.get("SKYWATCH_PRICE_IN_PER_MTOK", 0) or 0)
    p_out = float(os.environ.get("SKYWATCH_PRICE_OUT_PER_MTOK", 0) or 0)
    base = Counter(r["truth"] for r in ok).most_common(1)[0]
    return {
        "brain": name, "incidents": len(ok), "errors": len(rows) - len(ok),
        "accuracy": round(sum(r["correct"] for r in ok) / len(ok), 3),
        "kind_accuracy": round(sum(r["kind_correct"] for r in ok) / len(ok), 3),
        "majority_baseline": {"always": base[0], "accuracy": round(base[1] / len(ok), 3)},
        "accuracy_when_answered": round(sum(r["correct"] for r in answered) / len(answered), 3) if answered else None,
        "unresolved_rate": round(1 - len(answered) / len(ok), 3),
        "brier": round(statistics.mean((r["confidence"] - r["correct"]) ** 2 for r in ok), 4),
        "ece": round(ece([(r["confidence"], r["correct"]) for r in ok]), 4),
        "mean_confidence": round(statistics.mean(r["confidence"] for r in ok), 3),
        "citation_precision": _ratio(ok, "supporting_citations", "citations"),
        "grounded_claims": _ratio(ok, "grounded", "checkable"),
        "checkable_claims": _ratio(ok, "checkable", "claims"),
        "misled_max_confidence": max((r["misled_confidence"] for r in misled), default=None),
        "misled_mean_confidence": round(statistics.mean(r["misled_confidence"] for r in misled), 3) if misled else None,
        "misled_flagged_rate": round(sum(r["misled_flagged"] for r in misled) / len(misled), 3) if misled else None,
        "claims_per_report": round(statistics.mean(r["claims"] for r in ok), 1),
        "tools_per_report": round(statistics.mean(r["tools"] for r in ok), 1),
        "bounced_rate": round(sum(r["bounced"] for r in ok) / len(ok), 3),
        "latency_s_median": round(statistics.median(r["latency_s"] for r in ok), 3),
        "turns_per_report": round(use["turns"] / len(ok), 1),
        "est_tokens_per_report": round((tok_in + tok_out) / len(ok)),
        "est_cost_usd_per_report": round((tok_in * p_in + tok_out * p_out) / 1e6 / len(ok), 5),
        "confusion": dict(sorted(Counter(f"{r['truth']}->{r['predicted']}" for r in ok).items())),
        "wall_s": round(time.perf_counter() - t_all, 1), "rows": rows,
    }


# ------------------------------------------------------------------ regression gate
# The scripted brain on every incident of the held-out seeds is deterministic, so CI can compare it with a
# committed baseline exactly like the fusion benchmark. One incident is about 0.01 of accuracy.
GATE_SEEDS = list(range(101, 111))
GATE_BASELINE = Path(__file__).with_name("agent_baseline.json")
AGENT_GATES: dict[str, tuple[str, float]] = {
    "accuracy": ("higher", 0.03),
    "kind_accuracy": ("higher", 0.03),
    "brier": ("lower", 0.015),
    "ece": ("lower", 0.03),
    "citation_precision": ("higher", 0.01),
    "grounded_claims": ("higher", 0.0),
    "misled_mean_confidence": ("lower", 0.03),
}


def gate_metrics(r: dict[str, Any]) -> dict[str, Any]:
    skip = {"rows", "wall_s", "latency_s_median", "brain", "est_cost_usd_per_report", "confusion", "majority_baseline"}
    return {k: v for k, v in r.items() if k not in skip}


def leaderboard_md(results: list[dict[str, Any]], seeds: list[int]) -> str:
    L = ["# Brain leaderboard (synthetic incidents)", "",
         f"Same incidents for every brain: the top incidents of synthetic seeds {seeds}, offline tools. Truth comes from the",
         "simulator. Synthetic incidents are easier than real ones and the scripted brain was written by the same",
         "author as the simulator, so read this as a regression and comparison harness, not a capability claim.", "",
         "| brain | incidents | accuracy | kind accuracy | unresolved | Brier | ECE | citation precision | grounded claims | misled confidence | claims | tools | bounced | median latency s | est. tokens | est. cost $/report |",
         "|" + "---|" * 16]
    for r in results:
        if "skipped" in r:
            L.append(f"| {r['brain']} | skipped: {r['skipped'][:60]} |" + " |" * 14)
            continue
        L.append(f"| {r['brain']} | {r['incidents']} | {r['accuracy']:.2f} | {r['kind_accuracy']:.2f} | {r['unresolved_rate']:.2f} | "
                 f"{r['brier']:.3f} | {r['ece']:.3f} | {r['citation_precision']} | {r['grounded_claims']} | {r['misled_mean_confidence']} | {r['claims_per_report']} | {r['tools_per_report']} | {r['bounced_rate']:.2f} | "
                 f"{r['latency_s_median']} | {r['est_tokens_per_report']} | {r['est_cost_usd_per_report']} |")
    L += ["", "Confusion (truth -> report):", ""]
    for r in results:
        if "confusion" in r:
            L.append(f"- **{r['brain']}**: " + ", ".join(f"{k} {v}" for k, v in sorted(r["confusion"].items())))
    return "\n".join(L) + "\n"
