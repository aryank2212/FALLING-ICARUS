"""`skywatch live-bench`: cost of one live event at the start and at the end of a long synthetic run."""

from __future__ import annotations

import argparse
import json


def run(a: argparse.Namespace) -> int:
    from ..eval.live_bench import bench
    print(json.dumps(bench(a.hours, a.seed), indent=2))
    return 0


def register(sub) -> None:
    p = sub.add_parser("live-bench", help="time live events as history grows (synthetic)")
    p.add_argument("--hours", type=int, default=24)
    p.add_argument("--seed", type=int, default=11)
    p.set_defaults(fn=run)
