"""`skywatch agent-bench`: incident-agent benchmark, brain leaderboard and CI gate (synthetic ground truth)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def run(a: argparse.Namespace) -> int:
    from ..eval.agent_bench import GATE_SEEDS, leaderboard_md, run_brain
    if a.gate or a.write_baseline:
        return _gate(a)
    seeds = [int(s) for s in a.seeds.split(",")] if a.seeds else GATE_SEEDS[:5]
    cap = a.max_incidents or None
    results = [run_brain(b.strip(), seeds, cap, a.jobs if b.strip() == "scripted" else 1) for b in a.brains.split(",")]
    md = leaderboard_md(results, seeds)
    if a.out_md:
        Path(a.out_md).write_text(md)
    if a.out_json:
        Path(a.out_json).write_text(json.dumps(results, indent=1, default=str))
    print(md)
    return 0


def _gate(a: argparse.Namespace) -> int:
    from ..eval.agent_bench import AGENT_GATES, GATE_BASELINE, GATE_SEEDS, gate_metrics, run_brain
    from ..eval.gate import compare, format_result, github_annotations, load_baseline
    r = run_brain("scripted", GATE_SEEDS, None, a.jobs)
    cur = gate_metrics(r)
    print("confusion (truth -> report):", ", ".join(f"{k} {v}" for k, v in r["confusion"].items()))
    if a.write_baseline:
        GATE_BASELINE.write_text(json.dumps({
            "about": "Agent benchmark gate baseline. Written by `skywatch agent-bench --write-baseline`. "
                     "A PR that changes this file must justify the new numbers in its description.",
            "seeds": GATE_SEEDS, "gates": {k: {"better": b, "tolerance": t} for k, (b, t) in AGENT_GATES.items()},
            "metrics": cur}, indent=2) + "\n")
        print(f"baseline written to {GATE_BASELINE}")
        return 0
    base = load_baseline(GATE_BASELINE)
    res = compare(base, cur, GATE_SEEDS, gates=AGENT_GATES)
    table = format_result(res, cur, base, AGENT_GATES)
    print(table)
    github_annotations(res, table)
    return 0 if res.ok else 1


def register(sub) -> None:
    p = sub.add_parser("agent-bench", help="score investigation reports against synthetic truth; brain leaderboard; CI gate")
    p.add_argument("--brains", default="scripted", help="comma list: scripted,gemini,claude,ollama")
    p.add_argument("--seeds", default=None, help="default: 101-105")
    p.add_argument("--max-incidents", type=int, default=4, help="top incidents per seed (0 = all)")
    p.add_argument("--jobs", type=int, default=1, help="parallel processes (scripted brain only)")
    p.add_argument("--out-md", default=None, help="e.g. docs/leaderboard.md")
    p.add_argument("--out-json", default=None)
    p.add_argument("--gate", action="store_true", help="scripted brain, all incidents of seeds 101-110, compared with the baseline")
    p.add_argument("--write-baseline", action="store_true", help="rewrite skywatch/eval/agent_baseline.json on purpose")
    p.set_defaults(fn=run)
