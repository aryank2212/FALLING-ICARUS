"""`skywatch agent-bench`: incident-agent benchmark and brain leaderboard (synthetic ground truth)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def run(a: argparse.Namespace) -> int:
    from ..eval.agent_bench import leaderboard_md, run_brain
    seeds = [int(s) for s in a.seeds.split(",")]
    results = [run_brain(b.strip(), seeds, a.max_incidents) for b in a.brains.split(",")]
    md = leaderboard_md(results, seeds)
    if a.out_md:
        Path(a.out_md).write_text(md)
    if a.out_json:
        Path(a.out_json).write_text(json.dumps(results, indent=1, default=str))
    print(md)
    return 0


def register(sub) -> None:
    p = sub.add_parser("agent-bench", help="score investigation reports against synthetic truth; brain leaderboard")
    p.add_argument("--brains", default="scripted", help="comma list: scripted,gemini,ollama")
    p.add_argument("--seeds", default="101,102,103,104,105")
    p.add_argument("--max-incidents", type=int, default=4, help="top incidents per seed")
    p.add_argument("--out-md", default=None, help="e.g. docs/leaderboard.md")
    p.add_argument("--out-json", default=None)
    p.set_defaults(fn=run)
