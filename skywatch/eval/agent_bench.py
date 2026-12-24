"""Incident-agent benchmark with simulated ground truth (#19) and a brain leaderboard (#21).

The simulator knows what made every sound. An incident's truth is the majority label of its events:
a non-cooperative drone or helicopter, a known ADS-B aircraft the fusion failed to match, or noise.
Each brain investigates the same incidents (offline tools, same data) and is scored on:

* accuracy: does the report's leading classification name the right kind of source
  (``unresolved`` is scored separately: honest, but not an answer),
* calibration: Brier score of the stated confidence against being right,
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
from typing import Any

from ..agent.brain import Brain, BrainTurn, make_brain
from ..eval.metrics import parse_truth
from ..pipeline import run_fusion
from ..sim.synthetic import generate

KINDS = ("drone", "helicopter", "adsb", "noise", "unresolved", "other")


def incident_truth(inc: Any, events: dict[str, Any]) -> str:
    votes: Counter[str] = Counter()
    for eid in inc.event_ids:
        e = events.get(eid)
        if e is None or not e.truth:
            continue
        kind, _, cls = parse_truth(e.truth)
        votes["adsb" if kind == "adsb" else "noise" if kind == "noise" else (cls or "other")] += 1
    return votes.most_common(1)[0][0] if votes else "other"


def report_kind(classification: str) -> str:
    c = classification.casefold()
    if "unresolved" in c or "undetermined" in c:
        return "unresolved"
    if "noise" in c or "bird" in c or "wind" in c or "road" in c:
        return "noise"
    if "known" in c or "ads-b aircraft" in c or "mis-timed" in c:
        return "adsb"
    if "drone" in c:
        return "drone"
    if "helicopter" in c:
        return "helicopter"
    return "other"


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


def run_brain(kind: str, seeds: list[int], max_incidents: int = 4) -> dict[str, Any]:
    from ..agent.investigator import investigate_incident
    try:
        brain = Metered(make_brain(kind))
    except RuntimeError as e:
        return {"brain": kind, "skipped": str(e)}
    rows: list[dict[str, Any]] = []
    t_all = time.perf_counter()
    for s in seeds:
        sc = generate(seed=s)
        out = run_fusion(sc.stations, sc.tracks, sc.events, weather=sc.context.get("weather"))
        evs = {e.event_id: e for e in sc.events}
        for inc in out.incidents[:max_incidents]:
            brain.inner = make_brain(kind)   # brains may keep per-investigation state: fresh one per incident
            t0 = time.perf_counter()
            try:
                rep = investigate_incident(inc, out, sc, brain=brain, offline=True)
            except Exception as e:   # a brain outage is a result, not a crash
                rows.append({"seed": s, "incident": inc.incident_id, "error": f"{type(e).__name__}: {e}"[:200]})
                continue
            truth, got = incident_truth(inc, evs), report_kind(rep.classification)
            rows.append({"seed": s, "incident": inc.incident_id, "truth": truth, "predicted": got,
                         "classification": rep.classification, "confidence": rep.confidence, "correct": got == truth,
                         "claims": len(rep.claims), "tools": len({src["tool"] for src in rep.sources.values()}),
                         "bounced": any("unresolved validation" in w for w in rep.warnings),
                         "latency_s": round(time.perf_counter() - t0, 3)})
    ok = [r for r in rows if "error" not in r]
    if ok and all(r["bounced"] is False and r["claims"] <= 1 and r["predicted"] == "unresolved" and r["tools"] <= 1 for r in ok):
        return {"brain": brain.name, "skipped": "brain never answered (not running or not reachable?)"}
    if not ok:
        return {"brain": brain.name, "skipped": rows[0]["error"] if rows else "no incidents"}
    answered = [r for r in ok if r["predicted"] != "unresolved"]
    tok_in, tok_out = brain.chars_in / 4, brain.chars_out / 4
    p_in = float(os.environ.get("SKYWATCH_PRICE_IN_PER_MTOK", 0) or 0)
    p_out = float(os.environ.get("SKYWATCH_PRICE_OUT_PER_MTOK", 0) or 0)
    return {
        "brain": brain.name, "incidents": len(ok), "errors": len(rows) - len(ok),
        "accuracy": round(sum(r["correct"] for r in ok) / len(ok), 3),
        "accuracy_when_answered": round(sum(r["correct"] for r in answered) / len(answered), 3) if answered else None,
        "unresolved_rate": round(1 - len(answered) / len(ok), 3),
        "brier": round(statistics.mean((r["confidence"] - r["correct"]) ** 2 for r in ok), 4),
        "claims_per_report": round(statistics.mean(r["claims"] for r in ok), 1),
        "tools_per_report": round(statistics.mean(r["tools"] for r in ok), 1),
        "bounced_rate": round(sum(r["bounced"] for r in ok) / len(ok), 3),
        "latency_s_median": round(statistics.median(r["latency_s"] for r in ok), 3),
        "turns_per_report": round(brain.turns / len(ok), 1),
        "est_tokens_per_report": round((tok_in + tok_out) / len(ok)),
        "est_cost_usd_per_report": round((tok_in * p_in + tok_out * p_out) / 1e6 / len(ok), 5),
        "confusion": dict(Counter(f"{r['truth']}->{r['predicted']}" for r in ok)),
        "wall_s": round(time.perf_counter() - t_all, 1), "rows": rows,
    }


def leaderboard_md(results: list[dict[str, Any]], seeds: list[int]) -> str:
    L = ["# Brain leaderboard (synthetic incidents)", "",
         f"Same incidents for every brain: the top incidents of synthetic seeds {seeds}, offline tools. Truth comes from the",
         "simulator. Synthetic incidents are easier than real ones and the scripted brain was written by the same",
         "author as the simulator, so read this as a regression and comparison harness, not a capability claim.", "",
         "| brain | incidents | accuracy | when answered | unresolved | Brier | claims | tools | bounced | median latency s | est. tokens | est. cost $/report |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        if "skipped" in r:
            L.append(f"| {r['brain']} | skipped: {r['skipped'][:60]} |" + " |" * 10)
            continue
        L.append(f"| {r['brain']} | {r['incidents']} | {r['accuracy']:.2f} | {r['accuracy_when_answered']} | {r['unresolved_rate']:.2f} | "
                 f"{r['brier']:.3f} | {r['claims_per_report']} | {r['tools_per_report']} | {r['bounced_rate']:.2f} | "
                 f"{r['latency_s_median']} | {r['est_tokens_per_report']} | {r['est_cost_usd_per_report']} |")
    L += ["", "Confusion (truth -> report):", ""]
    for r in results:
        if "confusion" in r:
            L.append(f"- **{r['brain']}**: " + ", ".join(f"{k} {v}" for k, v in sorted(r["confusion"].items())))
    return "\n".join(L) + "\n"
